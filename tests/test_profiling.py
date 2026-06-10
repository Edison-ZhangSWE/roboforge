import numpy as np
import pytest

from roboforge.profiling import FASTTokenizer, benchmark_policy, benchmark_tokenizer
from roboforge.profiling.benchmark import make_action_chunks
from roboforge.profiling.tokenizer import dct_matrix


def test_dct_matrix_is_orthonormal():
    c = dct_matrix(32)
    np.testing.assert_allclose(c @ c.T, np.eye(32), atol=1e-10)


@pytest.fixture(scope="module")
def chunks():
    return make_action_chunks(24, chunk_size=50, seed=0)


@pytest.fixture(scope="module")
def fitted(chunks):
    return FASTTokenizer(chunk_size=50, n_merges=64).fit(chunks[:16])


def test_roundtrip_reconstruction(fitted, chunks):
    chunk = chunks[20]
    recon = fitted.decode(fitted.encode(chunk), dims=chunk.shape[1])
    rmse = float(np.sqrt(np.mean((recon - chunk) ** 2)))
    assert rmse < 0.05  # within ~3 degrees on radian-scale joint targets


def test_compression_beats_naive_binning(fitted, chunks):
    metrics = fitted.evaluate(chunks[16:])
    assert metrics["compression_vs_naive"] > 5.0
    assert metrics["tokens_per_step"] < 6.0


def test_bpe_merges_shrink_sequences(chunks):
    plain = FASTTokenizer(chunk_size=50, n_merges=0)
    merged = FASTTokenizer(chunk_size=50, n_merges=64).fit(chunks[:16])
    chunk = chunks[20]
    assert len(merged.encode(chunk)) < len(plain.encode(chunk))


def test_wrong_chunk_size_rejected(fitted):
    with pytest.raises(ValueError, match="expected chunk"):
        fitted.encode(np.zeros((10, 30)))


def test_benchmark_tokenizer_smoke():
    result = benchmark_tokenizer(n_train=8, n_eval=4, n_merges=16, iters=3)
    assert result.throughput > 0
    assert result.metrics["compression_vs_naive"] > 1.0
    assert result.latency_ms_p99 >= result.latency_ms_p50


def test_benchmark_policy_smoke():
    results = benchmark_policy(batch_sizes=(1, 8), iters=5, warmup=1)
    assert len(results) == 2
    assert all(r.throughput > 0 for r in results)
    # larger batches must improve samples/s on any sane backend
    assert results[1].throughput > results[0].throughput
