"""Use every GPU of the machine: many jobs, one per free GPU slot."""

from __future__ import annotations

import os
import queue
import subprocess
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any


def gpu_ids() -> list[str]:
    """Numbers of the NVIDIA GPUs, or [""] without any (a Mac, or CPU only)."""
    if visible := os.environ.get("CUDA_VISIBLE_DEVICES"):
        return visible.split(",")
    try:
        cmd = ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"]
        found = subprocess.run(cmd, capture_output=True, text=True).stdout.split()
    except FileNotFoundError:
        found = []
    return found or [""]


def gpu_env(gpu: str) -> dict[str, str]:
    """Environment for a process that may only see this GPU."""
    return os.environ | ({"CUDA_VISIBLE_DEVICES": gpu} if gpu else {})


def run_on_gpus(
    jobs: Iterable[Any], work: Callable[[Any, str], Any], gpus: list[str] | None = None
) -> list[Any]:
    """work(job, gpu) for every job, results in the order of the jobs. List a GPU twice to run two
    jobs on it at the same time."""
    gpus = gpus or gpu_ids()
    free: queue.Queue[str] = queue.Queue()
    for gpu in gpus:
        free.put(gpu)

    def one(job):
        gpu = free.get()
        try:
            return work(job, gpu)
        finally:
            free.put(gpu)

    with ThreadPoolExecutor(len(gpus)) as pool:
        return list(pool.map(one, jobs))
