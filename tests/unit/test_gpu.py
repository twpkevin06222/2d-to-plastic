import anyio

from img2print.core.gpu import gpu_job, vram_info


async def test_gpu_lock_serialises_jobs() -> None:
    log: list[str] = []

    async def job(name: str) -> None:
        async with gpu_job(name):
            log.append(f"start {name}")
            await anyio.sleep(0.05)
            log.append(f"end {name}")

    async with anyio.create_task_group() as tg:
        tg.start_soon(job, "a")
        tg.start_soon(job, "b")
    assert log in (
        ["start a", "end a", "start b", "end b"],
        ["start b", "end b", "start a", "end a"],
    )


def test_vram_info_without_cuda() -> None:
    assert vram_info() == {"available": False}
