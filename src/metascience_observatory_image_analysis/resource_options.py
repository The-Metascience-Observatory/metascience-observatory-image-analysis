"""Shared command-line resource overrides; never part of scientific identities."""
import os
from typing import Optional

import typer


def resource_options(
    device: Optional[str] = typer.Option(None, '--device', help='Execution: auto, cpu, cuda:N or mps.'),
    gpu_memory_gib: Optional[float] = typer.Option(None, '--gpu-memory-gib', min=0.01,
                                                  help='Accelerator memory ceiling; default 80% with headroom.'),
    gpu_reserve_gib: Optional[float] = typer.Option(None, '--gpu-reserve-gib', min=0,
                                                   help='Reserve VRAM for display/other applications.'),
    image_cpu_budget: Optional[int] = typer.Option(
        None, '--image-cpu-budget', min=1,
        help='Total image CPU slots across papers and stages; automatic reserves 10%.'),
    image_memory_gib: Optional[float] = typer.Option(
        None, '--image-memory-gib', min=0.01,
        help='Total image memory ceiling in GiB; automatic uses 75% available at startup.'),
):
    if device is not None:
        os.environ['METASCIENCE_DEVICE'] = device
        from .compute.devices import requested
        requested()
    if gpu_memory_gib is not None:
        os.environ['METASCIENCE_GPU_MEMORY_BYTES'] = str(int(gpu_memory_gib*1024**3))
    if gpu_reserve_gib is not None:
        os.environ['METASCIENCE_GPU_RESERVE_BYTES'] = str(int(gpu_reserve_gib*1024**3))
    if image_cpu_budget is not None:
        os.environ['METASCIENCE_IMAGE_CPU_BUDGET'] = str(image_cpu_budget)
    if image_memory_gib is not None:
        os.environ['METASCIENCE_IMAGE_MEMORY_BYTES'] = str(int(image_memory_gib*1024**3))
