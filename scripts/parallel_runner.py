import sys
import subprocess
import os
import queue
import shlex
from concurrent.futures import ThreadPoolExecutor

NUM_GPUS = int(os.environ.get("NUM_GPUS", 2))
JOBS_PER_GPU = int(os.environ.get("JOBS_PER_GPU", 8))

# Pool of GPU slots: a task borrows a slot and returns it when done, so each
# GPU always runs exactly JOBS_PER_GPU tasks regardless of task durations.
gpu_slots = queue.Queue()
for _ in range(JOBS_PER_GPU):
    for g in range(NUM_GPUS):
        gpu_slots.put(g)

def run_task(item):
    idx, cmd = item
    gpu = gpu_slots.get()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    output_dir = shlex.split(cmd.split('--output_dir ')[1])[0]
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "run.log")

    try:
        with open(log_path, "w") as logf:
            subprocess.run(cmd, shell=True, env=env, check=True, stdout=logf, stderr=subprocess.STDOUT)
        print(f"[SUCCESS] GPU {gpu} | {output_dir}", flush=True)
    except Exception as e:
        print(f"[FAILED]  GPU {gpu} | {output_dir} — see {log_path}", flush=True)
    finally:
        gpu_slots.put(gpu)

if __name__ == "__main__":
    tasks_file = sys.argv[1] if len(sys.argv) > 1 else "tasks.txt"
    with open(tasks_file, "r") as f:
        commands = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(commands)} tasks. Running {NUM_GPUS * JOBS_PER_GPU} in parallel across {NUM_GPUS} GPUs...", flush=True)

    with ThreadPoolExecutor(max_workers=NUM_GPUS * JOBS_PER_GPU) as executor:
        list(executor.map(run_task, enumerate(commands)))
