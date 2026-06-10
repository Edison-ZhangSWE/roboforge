import asyncio

from roboforge.telemetry import HumanoidSimulator, TelemetryHub


def test_hub_fanout_and_latest():
    async def scenario():
        hub = TelemetryHub(max_queue=4)
        sim = HumanoidSimulator("rf-01", seed=0)

        received = []

        async def consumer():
            async for frame in hub.subscribe():
                received.append(frame)
                if len(received) == 3:
                    return

        task = asyncio.create_task(consumer())
        await asyncio.sleep(0)  # let consumer register its queue
        for _ in range(3):
            hub.publish(sim.step())
        await asyncio.wait_for(task, timeout=2)

        assert [f.seq for f in received] == [1, 2, 3]
        assert hub.latest("rf-01").seq == 3
        assert hub.stats["frames_published"] == 3

    asyncio.run(scenario())


def test_hub_drops_oldest_when_full():
    async def scenario():
        hub = TelemetryHub(max_queue=2)
        sim = HumanoidSimulator("rf-01", seed=0)

        agen = hub.subscribe()
        first = asyncio.ensure_future(agen.__anext__())
        await asyncio.sleep(0)
        first.cancel()  # queue stays registered, nobody consuming

        agen2 = hub.subscribe()
        fut = asyncio.ensure_future(agen2.__anext__())
        await asyncio.sleep(0)

        for _ in range(5):
            hub.publish(sim.step())
        frame = await asyncio.wait_for(fut, timeout=2)
        # Oldest frames were evicted while the consumer was starved, so the first
        # frame it sees is a later one and the drop counter reflects the evictions.
        assert frame.seq > 1
        assert hub.stats["frames_dropped"] > 0
        await agen.aclose()
        await agen2.aclose()

    asyncio.run(scenario())
