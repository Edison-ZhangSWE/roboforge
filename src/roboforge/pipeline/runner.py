"""Pipeline runner: parallel episode processing into content-addressed tar shards.

Output layout (WebDataset-style, streamable straight into a dataloader):

    out_dir/
      run-<id>/
        shard-00000.tar     # N processed episodes (.npz members)
        shard-00001.tar
        manifest.json       # config, per-shard sha256 + sizes, rejects, throughput

Execution backends:
    * ``process`` — ``ProcessPoolExecutor``; the per-episode worker is a module-level
      function and stages are frozen dataclasses, so everything pickles cleanly.
    * ``serial`` — in-process; used for debugging and small runs.
    * ``ray``    — optional (``pip install roboforge[ray]``); same worker fanned out
      with ``ray.remote`` for multi-node scale-out without code changes.

The manifest's per-shard sha256 makes shards content-addressed: downstream training
jobs can verify integrity and cache by hash, and reruns are diffable.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
import tempfile
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from roboforge.pipeline.stages import StageError, build_default_stages
from roboforge.schema import Episode


@dataclass
class PipelineConfig:
    target_fps: float = 25.0
    shard_size: int = 8
    workers: int = 4
    executor: str = "process"  # process | serial | ray
    stages: list = field(default_factory=list)

    def resolved_stages(self) -> list:
        return self.stages or build_default_stages(self.target_fps)


class ShardEntry(BaseModel):
    shard: str
    episodes: list[str]
    bytes: int
    sha256: str


class RunManifest(BaseModel):
    run_id: str
    created_at: float
    input_dir: str
    output_dir: str
    executor: str
    workers: int
    target_fps: float
    shard_size: int
    shards: list[ShardEntry]
    rejected: dict[str, str]
    episodes_in: int
    episodes_out: int
    wall_time_s: float
    episodes_per_s: float
    bytes_out: int


def _process_one(args: tuple[str, list, str]) -> tuple[str, str | None, str | None]:
    """Worker: load -> stages -> save processed npz. Returns (src, tmp_path, error)."""
    src, stages, tmp_dir = args
    try:
        ep = Episode.load(src)
        for stage in stages:
            ep = stage(ep)
        out = Path(tmp_dir) / f"{ep.meta.episode_id}.npz"
        ep.save(out)
        return src, str(out), None
    except StageError as exc:
        return src, None, str(exc)
    except Exception as exc:  # noqa: BLE001 - workers must never crash the run
        return src, None, f"unexpected: {exc!r}"


def _map_jobs(jobs: list[tuple], config: PipelineConfig) -> list[tuple]:
    if config.executor == "serial" or config.workers <= 1:
        return [_process_one(j) for j in jobs]
    if config.executor == "ray":
        import ray

        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, log_to_driver=False)
        remote = ray.remote(_process_one)
        return ray.get([remote.remote(j) for j in jobs])
    with ProcessPoolExecutor(max_workers=config.workers) as pool:
        return list(pool.map(_process_one, jobs))


def run_pipeline(
    input_dir: str | Path,
    output_dir: str | Path,
    config: PipelineConfig | None = None,
) -> RunManifest:
    config = config or PipelineConfig()
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    sources = sorted(str(p) for p in input_dir.glob("*.npz"))
    if not sources:
        raise FileNotFoundError(f"no .npz episodes found in {input_dir}")

    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    run_dir = output_dir / f"run-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    stages = config.resolved_stages()

    start = time.perf_counter()
    rejected: dict[str, str] = {}
    processed: list[str] = []

    with tempfile.TemporaryDirectory(prefix="roboforge-") as tmp_dir:
        jobs = [(src, stages, tmp_dir) for src in sources]
        for src, tmp_path, error in _map_jobs(jobs, config):
            if error is not None:
                rejected[Path(src).name] = error
            else:
                processed.append(tmp_path)  # type: ignore[arg-type]

        shards: list[ShardEntry] = []
        for i in range(0, len(processed), config.shard_size):
            members = processed[i : i + config.shard_size]
            shard_name = f"shard-{i // config.shard_size:05d}.tar"
            shard_path = run_dir / shard_name
            with tarfile.open(shard_path, "w") as tar:
                for member in members:
                    tar.add(member, arcname=Path(member).name)
            digest = hashlib.sha256(shard_path.read_bytes()).hexdigest()
            shards.append(
                ShardEntry(
                    shard=shard_name,
                    episodes=[Path(m).stem for m in members],
                    bytes=shard_path.stat().st_size,
                    sha256=digest,
                )
            )

    wall = time.perf_counter() - start
    manifest = RunManifest(
        run_id=run_id,
        created_at=time.time(),
        input_dir=str(input_dir),
        output_dir=str(run_dir),
        executor=config.executor,
        workers=config.workers,
        target_fps=config.target_fps,
        shard_size=config.shard_size,
        shards=shards,
        rejected=rejected,
        episodes_in=len(sources),
        episodes_out=len(processed),
        wall_time_s=round(wall, 3),
        episodes_per_s=round(len(sources) / wall, 2),
        bytes_out=sum(s.bytes for s in shards),
    )
    (run_dir / "manifest.json").write_text(json.dumps(manifest.model_dump(), indent=2))
    return manifest


def load_manifests(output_dir: str | Path) -> list[RunManifest]:
    """Read every run manifest under an output directory, newest first."""
    out = []
    for path in Path(output_dir).glob("run-*/manifest.json"):
        out.append(RunManifest(**json.loads(path.read_text())))
    return sorted(out, key=lambda m: m.created_at, reverse=True)
