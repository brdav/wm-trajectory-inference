#!/usr/bin/env python3
"""Stage 1: infer the ego trajectory of every recording listed in the segment manifest.

Run once inside an allocation that has the container attached (see slurm/ego_trajectory.sbatch):

    srun --environment=vggtslam_env_ext python -m natix_reality.ego.batch --num_gpus 4 --workers_per_gpu 4

Architecture:
  - One persistent GPU worker process per (GPU, worker slot). Each loads the geometry model once and then
    takes recordings from a shared queue. GPU compute is bursty (the rest of a recording is CPU-side
    orchestration), so several workers per GPU keep it busy.
  - A thread pool extracts frames (ffmpeg) for upcoming recordings while the GPUs work on earlier ones.
    A semaphore (--extract_lookahead) bounds how many recordings are extracted but not yet processed, so
    the node-local scratch directory does not fill up.
  - The recordings come from the segment manifest (natix_reality/segments.py), not from walking the dataset.
    A recording is skipped when it has a loose result.npz, an ok row in <out_root>/_pipeline/ego_runs.jsonl,
    or its result.npz inside its session zip (natix_reality/ego/pack_sessions.py). A run that hits the
    wall-time limit can therefore simply be resubmitted.
  - GPS fusion (natix_reality/ego/gps_osm/fusion.py) runs for recordings with a sibling FRONT_*.csv
    (same basename); disable it with --no-gps_fusion.

Camera intrinsics: a recording with a valid sibling FIXED_METADATA.json (natix_reality/ego/frames.py) is
undistorted in memory by the odometry pipeline and the rectified intrinsics are fixed in the SLAM.
Otherwise the raw frames are used and the SLAM self-calibrates one shared intrinsics set per recording.
use_ray_pose, overlapping_window_size and ref_view_strategy keep the SlamParams defaults.

Every outcome (ok, failed, worker died, extraction failed) is appended as one JSON row to the run log.
"""
import argparse
import json
import os
import queue
import shutil
import sys
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# open3d can fail to load in the container with "cannot allocate memory in static TLS block". glibc reads
# GLIBC_TUNABLES when a process starts, so it must be set here, before the GPU worker processes are spawned.
os.environ.setdefault("GLIBC_TUNABLES", "glibc.rtld.optional_static_tls=4000000")

from natix_reality.ego.frames import extract_one, resolve_camera_meta  # noqa: E402
from natix_reality.ego.odometry.params import SlamParams  # noqa: E402
from natix_reality.ego.session_pack import session_zip_path  # noqa: E402
from natix_reality.ego.undistort import session_cache_dir  # noqa: E402
from natix_reality.osm.regions import region_candidates  # noqa: E402
from natix_reality.paths import DATASET_ROOT, SEGMENT_MANIFEST, TRAJ_ROOT, runs_manifest  # noqa: E402
from natix_reality.segments import source_videos  # noqa: E402

_WORKER_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                       "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


# -- which recordings to process ------------------------------------------------------------------

def _processed_recording_ids(out_root):
    """Source-video paths with an ok row in the run log (rows keep the key `video_path`)."""
    done = set()
    path = Path(runs_manifest(out_root))
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("ok") is True:
                    done.add(row["video_path"])
    return done


_ZIP_MEMBERS = {}  # session zip path -> member names, read once


def _result_in_session_zip(out_dir):
    """True if the recording's session was packed and its result.npz is a member of the zip. A recording
    added to a packed session later is not found there, so it is processed and merged in by pack_sessions."""
    zip_path = session_zip_path(out_dir)
    if not zip_path.exists():
        return False
    names = _ZIP_MEMBERS.get(zip_path)
    if names is None:
        with zipfile.ZipFile(zip_path) as zf:
            names = _ZIP_MEMBERS[zip_path] = set(zf.namelist())
    return str(out_dir.relative_to(session_cache_dir(out_dir)) / "result.npz") in names


def recordings_to_process(dataset_root, out_root, scratch_dir, countries, limit, force=False,
                          osm_extracts_dir=None, segment_manifest=SEGMENT_MANIFEST):
    """Yield one job dict per manifest recording that is not processed yet (a generator, so extraction starts
    on the first one right away). `force` reprocesses everything; `limit` stops after that many recordings.

    Frames go under scratch_dir (node-local), not under the shared output filesystem: writing and deleting
    hundreds of small files per recording there would exhaust its inode budget.
    """
    dataset_root, out_root = Path(dataset_root), Path(out_root)
    videos = source_videos(segment_manifest, countries)
    done = set() if force else _processed_recording_ids(out_root)
    print(f"recordings_to_process: {len(videos)} source videos in {segment_manifest}"
          f"{' (countries: ' + ', '.join(countries) + ')' if countries else ''}; "
          f"{len(done)} have an ok row in {runs_manifest(out_root)}", flush=True)
    n_done = n_zip_only = n_new = n_into_packed = 0
    for rel_str in videos:
        rel = Path(rel_str)
        video_path = dataset_root / rel
        out_dir = out_root / rel.with_suffix("")
        if not force:
            if (out_dir / "result.npz").exists() or str(video_path) in done:
                n_done += 1
                continue
            if _result_in_session_zip(out_dir):
                n_done += 1
                n_zip_only += 1
                continue
        if session_zip_path(out_dir).exists():
            n_into_packed += 1
        region_pbf_path, fallback_region_pbf_paths = region_candidates(rel, video_path, osm_extracts_dir)
        yield {
            "video_path": video_path,
            "out_dir": out_dir,
            "frames_dir": Path(scratch_dir) / rel.with_suffix("") / "frames",
            "camera_meta": resolve_camera_meta(video_path),
            "osm_region_pbf_path": region_pbf_path,
            "osm_fallback_region_pbf_paths": fallback_region_pbf_paths,
        }
        n_new += 1
        if limit and n_new >= limit:
            return
    print(f"recordings_to_process: {n_done} already processed ({n_zip_only} only found inside a session zip, "
          f"without a run-log row), {n_new} to process ({n_into_packed} in an already-packed session)",
          flush=True)


# -- GPU worker process ---------------------------------------------------------------------------

def _gps_inputs(job, gps_fusion):
    """(gps_csv, region extract, fallback extracts) for run_video; all None when fusion is off or the
    recording has no sibling CSV."""
    gps_csv = region = fallback = None
    if gps_fusion:
        sibling_csv = job["video_path"].with_suffix(".csv")
        if sibling_csv.exists():
            gps_csv = str(sibling_csv)
            if job.get("osm_region_pbf_path"):
                region = str(job["osm_region_pbf_path"])
            if job.get("osm_fallback_region_pbf_paths"):
                fallback = [str(p) for p in job["osm_fallback_region_pbf_paths"]]
    return gps_csv, region, fallback


def gpu_worker(gpu_id, run_cfg, job_queue, result_queue, keep_frames, gps_fusion, cpu_threads):
    """Worker process: load the model once, then process jobs from job_queue until a None arrives."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # Without a cap every worker sizes its thread pools off the node's full core count, and many workers
    # oversubscribe the CPUs heavily. The native libraries read these variables when first used, so they
    # must be set before torch is imported.
    for var in _WORKER_THREAD_VARS:
        os.environ[var] = str(cpu_threads)
    import torch

    from natix_reality.ego.odometry import pipeline
    torch.set_num_threads(cpu_threads)

    backend = pipeline.build_backend(run_cfg["params"], "cuda")

    while True:
        t_wait = time.time()
        job = job_queue.get()
        if job is None:
            break
        print(f"gpu{gpu_id} waited {time.time() - t_wait:.2f}s for the next job "
              f"(extraction is not keeping up if this is large)", flush=True)

        video_path, out_dir, frames_dir = job["video_path"], job["out_dir"], job["frames_dir"]
        recording_id = str(video_path)
        pid = os.getpid()
        t0 = time.time()
        # Reported before any risky work: if this process dies uncaught (OOM kill, CUDA error, segfault),
        # the main process knows which recording was in flight (see BatchRun._reap_dead_workers).
        result_queue.put({"video_path": recording_id, "gpu": gpu_id, "pid": pid, "status": "started",
                          "out_dir": str(out_dir)})
        try:
            if job.get("undistort_warning"):
                print(f"[WARN] {recording_id}: undistortion failed, using raw frames with shared "
                      f"intrinsics instead:\n{job['undistort_warning']}", file=sys.stderr, flush=True)

            gps_csv, region_pbf, fallback_pbfs = _gps_inputs(job, gps_fusion)
            gps_fusion_info = pipeline.run_video(
                run_cfg["params"], backend, job["image_folder"], str(out_dir / "result.npz"), str(video_path),
                run_cfg["extraction_fps"], fixed_intrinsics=job["fixed_intrinsics_str"],
                shared_intrinsics=job["fixed_intrinsics_str"] is None,
                undistort_maps_path=job.get("undistort_maps_path"), dense_log=run_cfg["dense_log"],
                gps_csv=gps_csv, osm_region_pbf_path=region_pbf, osm_fallback_region_pbf_paths=fallback_pbfs,
                gps_max_dt=run_cfg["gps_max_dt"])

            if not keep_frames:
                shutil.rmtree(frames_dir.parent, ignore_errors=True)

            result_queue.put({"video_path": recording_id, "gpu": gpu_id, "pid": pid, "ok": True,
                              "seconds": time.time() - t0,
                              "fixed_intrinsics": job["fixed_intrinsics_str"] is not None,
                              "gps_fusion": gps_fusion_info})
        except Exception:
            result_queue.put({"video_path": recording_id, "gpu": gpu_id, "pid": pid, "ok": False,
                              "seconds": time.time() - t0, "error": traceback.format_exc()})


# -- main process ---------------------------------------------------------------------------------

class BatchRun:
    """One batch run: frames are extracted on a thread pool, fed to the GPU worker processes, and every outcome
    is appended to <run_log_dir>/_pipeline/ego_runs.jsonl."""

    def __init__(self, args, recordings, run_cfg, run_log_dir):
        self.args = args
        self.recordings = recordings
        self.run_cfg = run_cfg
        self.run_log_path = Path(runs_manifest(run_log_dir))
        self.done = 0
        self.submitted = 0  # recordings submitted for extraction so far
        self.fixed_count = self.shared_count = 0
        self.in_progress = {}  # worker pid -> {"video_path", "out_dir"} of the job it is on
        self.feeder_error = None
        self.extract_done_q = queue.Queue()
        self.workers = []
        self.run_log = None
        self.extract_slot = None

    # -- workers and run log

    def _start_workers(self):
        import multiprocessing as mp
        args = self.args
        ctx = mp.get_context("spawn")
        self.job_queue = ctx.Queue()
        self.result_queue = ctx.Queue()
        total_workers = args.num_gpus * args.workers_per_gpu
        # leave one worker's share of the cores to the ffmpeg extraction pool
        cpu_threads = args.cpu_threads_per_worker or max(1, (os.cpu_count() or 1) // (total_workers + 1))
        print(f"Capping each of {total_workers} GPU worker processes to {cpu_threads} CPU threads "
              f"(OMP/MKL/OpenBLAS/torch)", flush=True)
        self.workers = [
            ctx.Process(target=gpu_worker, args=(gpu_id, self.run_cfg, self.job_queue, self.result_queue,
                                                 args.keep_frames, args.gps_fusion, cpu_threads))
            for gpu_id in range(args.num_gpus)
            for _ in range(args.workers_per_gpu)
        ]
        for w in self.workers:
            w.start()

    def _record(self, row):
        self.run_log.write(json.dumps(row) + "\n")
        self.run_log.flush()

    def _reap_dead_workers(self):
        """Handle workers that died uncaught (OOM kill, CUDA error, segfault) mid-recording: such a job never
        sends a completion message. Log it as failed and delete its partial output, so that a later run
        does not mistake the partial result.npz for a finished recording."""
        for w in self.workers:
            if w.is_alive():
                continue
            lost = self.in_progress.pop(w.pid, None)
            if lost is None:
                continue  # died after its last job, or never got one
            self.done += 1
            self.extract_slot.release()
            err = (f"gpu_worker process (pid={w.pid}) died without completing this recording "
                   f"(exitcode={w.exitcode}) -- likely an OOM/SIGKILL or a fatal CUDA/driver "
                   f"crash, neither catchable as a Python exception")
            self._record({"video_path": lost["video_path"], "ok": False, "error": err})
            print(f"[{self.done}/{self.submitted}] FAIL (worker died) {lost['video_path']}: {err}",
                  file=sys.stderr, flush=True)
            out_dir = Path(lost["out_dir"])
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)

    def _drain_results(self, block=False):
        while True:
            try:
                res = self.result_queue.get(block=block, timeout=1 if block else None)
            except Exception:
                break
            if res.get("status") == "started":
                self.in_progress[res["pid"]] = {"video_path": res["video_path"], "out_dir": res["out_dir"]}
                continue
            self.in_progress.pop(res["pid"], None)
            self.done += 1
            self.extract_slot.release()
            # gpu and pid only identify the worker process; they are not part of the logged row
            self._record({k: v for k, v in res.items() if k not in ("gpu", "pid")})
            status = "OK" if res["ok"] else "FAIL"
            print(f"[{self.done}/{self.submitted}] {status} gpu{res['gpu']} {res['seconds']:.1f}s {res['video_path']}",
                  flush=True)
            if not res["ok"]:
                print(res["error"], file=sys.stderr, flush=True)
        self._reap_dead_workers()

    # -- extraction

    def _tap(self, recording):
        if recording["camera_meta"]:
            self.fixed_count += 1
        else:
            self.shared_count += 1
        return recording

    def _feed(self, pool):
        """Feeder thread: submit each selected recording for extraction, at most `extract_lookahead` ahead of
        the GPUs. It must run concurrently with the main thread, because only _drain_results releases slots.
        Always ends with the None sentinel, also when the selection fails (run() re-raises the error)."""
        try:
            for recording in self.recordings:
                self.extract_slot.acquire()
                self.submitted += 1
                pool.submit(extract_one, self._tap(recording), self.args.fps, self.args.ffmpeg_threads) \
                    .add_done_callback(lambda fut: self.extract_done_q.put(fut.result()))
        except BaseException:
            self.feeder_error = traceback.format_exc()
        finally:
            self.extract_done_q.put(None)

    def _collect_extractions(self):
        """Main thread: hand each extracted recording to the GPU workers until the selection is exhausted and
        every submitted recording has come back."""
        selection_done = False
        extract_completed = 0
        while not (selection_done and extract_completed >= self.submitted):
            # The timeout is needed: when every lookahead slot is taken and the GPU results arrive before the
            # next extraction, nothing else would call _drain_results to free a slot for the feeder.
            try:
                item = self.extract_done_q.get(timeout=1.0)
            except queue.Empty:
                self._drain_results(block=False)
                continue
            if item is None:
                selection_done = True
                print(f"{self.submitted} recordings selected ({self.fixed_count} with fixed intrinsics, "
                      f"{self.shared_count} with shared intrinsics)", flush=True)
                continue
            extract_completed += 1
            recording, err = item
            if err:
                self.extract_slot.release()
                self.done += 1
                self._record({"video_path": str(recording["video_path"]), "ok": False, "stage": "extract",
                              "error": err})
                print(f"[{self.done}/{self.submitted}] FAIL extract {recording['video_path']}: {err}",
                      file=sys.stderr, flush=True)
                continue
            self.job_queue.put(recording)
            self._drain_results(block=False)

    # -- run

    def run(self):
        args = self.args
        self._start_workers()
        self.run_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_log = open(self.run_log_path, "a")

        lookahead = args.extract_lookahead or max(4, 2 * len(self.workers))
        # Recordings extracted but not yet finished by a GPU worker. Acquired before a recording is submitted
        # for extraction, released when its worker finishes or its extraction fails.
        self.extract_slot = threading.Semaphore(lookahead)

        print(f"Extracting frames with {args.num_extract_workers} workers "
              f"(ffmpeg_threads={args.ffmpeg_threads} each), "
              f"feeding {len(self.workers)} GPU workers ({args.num_gpus} GPUs x {args.workers_per_gpu}, "
              f"extract_lookahead={lookahead})...", flush=True)

        with ThreadPoolExecutor(max_workers=args.num_extract_workers) as pool:
            feeder_thread = threading.Thread(target=self._feed, args=(pool,), daemon=True)
            feeder_thread.start()
            self._collect_extractions()
            feeder_thread.join()

        for _ in self.workers:
            self.job_queue.put(None)
        while self.done < self.submitted and any(w.is_alive() for w in self.workers):
            self._drain_results(block=True)
        self._drain_results(block=False)
        for w in self.workers:
            w.join()
        self._reap_dead_workers()  # in case the very last worker died right at this boundary

        self.run_log.close()
        print(f"Done. {self.done}/{self.submitted} accounted for. See {self.run_log_path}")
        if self.feeder_error:
            # recordings selected before the failure were processed; the non-zero exit also stops the
            # self-resubmitting job
            raise RuntimeError(f"recording selection failed:\n{self.feeder_error}")


def build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_root", default=DATASET_ROOT,
                   help="Dataset root that the manifest's relative video paths are resolved against")
    p.add_argument("--out_root", default=TRAJ_ROOT,
                   help="Output root mirroring the dataset structure, one directory per recording; "
                        "the run log is appended under _pipeline/")
    p.add_argument("--segment_manifest", default=SEGMENT_MANIFEST,
                   help="Segment manifest (parquet or hive-partitioned parquet directory); its "
                        "source_video_path column names the recordings")
    p.add_argument("--countries", nargs="*", default=None,
                   help="Restrict to these countries (first path component, e.g. France Latvia). Default: all")
    p.add_argument("--limit", type=int, default=None, help="Only process the first N unprocessed recordings")
    p.add_argument("--fps", type=float, default=10.0, help="ffmpeg frame-extraction fps")
    p.add_argument("--num_gpus", type=int, default=4)
    p.add_argument("--workers_per_gpu", type=int, default=1,
                   help="GPU worker processes sharing each GPU (total = num_gpus * workers_per_gpu). "
                        "Each worker holds its own model copy, so mind the GPU memory")
    p.add_argument("--num_extract_workers", type=int, default=64, help="Concurrent ffmpeg extraction workers")
    p.add_argument("--cpu_threads_per_worker", type=int, default=None,
                   help="OMP/MKL/OpenBLAS/torch thread cap per GPU worker. "
                        "Default: max(1, cpu_count // (num_gpus * workers_per_gpu + 1))")
    p.add_argument("--extract_lookahead", type=int, default=None,
                   help="Max recordings extracted but not yet processed by a GPU worker, which bounds the "
                        "frames held in --scratch_dir. Default: max(4, 2 * num_gpus * workers_per_gpu)")
    p.add_argument("--ffmpeg_threads", type=int, default=0, help="ffmpeg -threads for decoding (0 = auto)")
    p.add_argument("--keep_frames", action="store_true",
                   help="Keep the extracted frames after a recording's trajectory is saved")
    p.add_argument("--scratch_dir", default="/dev/shm/natix_reality_frames",
                   help="Node-local scratch directory for the extracted frames (deliberately not under "
                        "--out_root, see recordings_to_process)")
    p.add_argument("--gps_fusion", action=argparse.BooleanOptionalAction, default=True,
                   help="Also align each trajectory to the road network using the sibling GPS CSV")
    p.add_argument("--force", action="store_true", help="Reprocess recordings even if they are already done")
    p.add_argument("--dense_log", action="store_true",
                   help="Also write the dense point cloud (result_points.pcd) per recording (large; for debugging)")
    # SLAM settings (SlamParams); use_ray_pose, overlapping_window_size and ref_view_strategy are not flags
    d = SlamParams()
    p.add_argument("--model_backend", default=d.model_backend, choices=["vggt", "da3"])
    p.add_argument("--da3_checkpoint", default=d.da3_checkpoint)
    p.add_argument("--submap_size", type=int, default=d.submap_size)
    p.add_argument("--max_loops", type=int, default=d.max_loops)
    p.add_argument("--min_disparity", type=float, default=d.min_disparity)
    p.add_argument("--conf_threshold", type=float, default=d.conf_threshold)
    p.add_argument("--lc_thres", type=float, default=d.lc_thres)
    p.add_argument("--gps_max_dt", type=float, default=0.5)
    p.add_argument("--osm_extracts_dir", type=str, default=None,
                   help="Directory of pre-downloaded OSM region extracts, one per country (and US state), "
                        "see natix_reality/osm/download_extracts.py. A recording without a matching "
                        "extract skips GPS fusion. Default: <out_root>/_osm_extracts")
    return p


def main():
    args = build_arg_parser().parse_args()
    osm_extracts_dir = args.osm_extracts_dir or str(Path(args.out_root) / "_osm_extracts")
    recordings = recordings_to_process(args.dataset_root, args.out_root, args.scratch_dir, args.countries,
                                       args.limit, args.force, osm_extracts_dir, args.segment_manifest)
    run_cfg = dict(
        params=SlamParams(
            model_backend=args.model_backend, da3_checkpoint=args.da3_checkpoint, submap_size=args.submap_size,
            max_loops=args.max_loops, min_disparity=args.min_disparity, conf_threshold=args.conf_threshold,
            lc_thres=args.lc_thres),
        extraction_fps=args.fps, gps_max_dt=args.gps_max_dt, dense_log=args.dense_log,
    )
    BatchRun(args, recordings, run_cfg, Path(args.out_root)).run()


if __name__ == "__main__":
    main()
