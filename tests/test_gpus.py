"""Running jobs on several GPUs."""

import threading
import time

from perception.gpus import gpu_env, run_on_gpus


def test_one_job_per_gpu_at_a_time_and_results_in_order():
    busy, most, lock = {}, {}, threading.Lock()

    def work(job, gpu):
        with lock:
            busy[gpu] = busy.get(gpu, 0) + 1
            most[gpu] = max(most.get(gpu, 0), busy[gpu])
        time.sleep(0.01)
        with lock:
            busy[gpu] -= 1
        return job * 10

    assert run_on_gpus(range(8), work, ["0", "1"]) == [j * 10 for j in range(8)]
    assert most == {"0": 1, "1": 1}


def test_a_process_sees_only_its_gpu():
    assert gpu_env("3")["CUDA_VISIBLE_DEVICES"] == "3"
