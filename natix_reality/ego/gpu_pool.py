"""What the two GPU drivers (ego.batch, ego.depth_scale) share: one worker process per (GPU, slot).

Import-safe before torch: the thread-count variables must be set before torch is first imported in a worker.
"""
import os

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS")


def cpu_threads(n_workers):
    """CPU threads per GPU worker: the cores of the node, shared with one more worker's worth for the ffmpeg pool.
    Without a cap every worker sizes its thread pools off the full core count and the CPUs are oversubscribed."""
    return max(1, (os.cpu_count() or 1) // (n_workers + 1))


def set_worker_env(gpu_id, threads):
    """In a worker process, before importing torch: bind it to one GPU and cap the threads of the native libraries."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    for var in _THREAD_VARS:
        os.environ[var] = str(threads)


def start_workers(ctx, target, num_gpus, workers_per_gpu, *args):
    """Start `workers_per_gpu` processes `target(gpu_id, *args)` per GPU (spawn context `ctx`); returns them."""
    workers = [ctx.Process(target=target, args=(gpu_id, *args))
               for gpu_id in range(num_gpus) for _ in range(workers_per_gpu)]
    for w in workers:
        w.start()
    return workers

