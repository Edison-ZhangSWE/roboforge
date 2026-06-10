"""Async fan-out hub decoupling telemetry producers from WebSocket consumers.

Each subscriber gets a bounded queue; slow consumers drop the oldest frame rather than
applying backpressure to the control-rate producer (lossy-but-live semantics, the
standard choice for operations dashboards).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

from roboforge.schema import TelemetryFrame


class TelemetryHub:
    def __init__(self, max_queue: int = 64) -> None:
        self._max_queue = max_queue
        self._subscribers: set[asyncio.Queue[TelemetryFrame]] = set()
        self._latest: dict[str, TelemetryFrame] = {}
        self._frames_published = 0
        self._frames_dropped = 0

    # -- producer side -----------------------------------------------------------------

    def publish(self, frame: TelemetryFrame) -> None:
        self._latest[frame.robot_id] = frame
        self._frames_published += 1
        for queue in self._subscribers:
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                    self._frames_dropped += 1
            queue.put_nowait(frame)

    # -- consumer side -----------------------------------------------------------------

    async def subscribe(self) -> AsyncIterator[TelemetryFrame]:
        queue: asyncio.Queue[TelemetryFrame] = asyncio.Queue(self._max_queue)
        self._subscribers.add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._subscribers.discard(queue)

    # -- introspection -----------------------------------------------------------------

    def latest(self, robot_id: str) -> TelemetryFrame | None:
        return self._latest.get(robot_id)

    def latest_all(self) -> list[TelemetryFrame]:
        return list(self._latest.values())

    @property
    def stats(self) -> dict[str, int]:
        return {
            "subscribers": len(self._subscribers),
            "frames_published": self._frames_published,
            "frames_dropped": self._frames_dropped,
        }
