#!/usr/bin/env python3
"""Depth-based scale of the visual odometry, for recordings without a usable GPS scale (DA3Metric-Large).

The visual odometry (VGGT-SLAM) works in an arbitrary unit. For every recording that the quality control
(natix_reality.ego.quality) routed to `needs_metric_scale` (no usable GPS scale) or `needs_scale_check` (GPS scale to be
cross-checked), this script

  1. extracts the frames and undistorts them with the calibration of the recording (like natix_reality.ego.batch),
  2. re-runs the visual odometry with dense point-cloud logging and without GPS fusion (the point cloud gives the depth
     in the unit of the odometry; the batch run does not store it),
  3. runs DA3Metric-Large on --n_frames evenly spaced keyframes and converts its output to meters with the calibrated
     rectified focal length (metric = network output * focal_px / 300, the focal length rescaled to the network input),
  4. compares this metric depth with the point cloud projected into the same frame (z-depth, nearest point per pixel;
     sky, far pixels and the hood are masked): scale = median(metric depth / odometry depth) over the frames.

The scale is accurate to about +-10 %.

Output: a transient <work_dir>/<video path relative to the dataset, without .mp4>/metric_scale.npz per recording with
frame_ids, slam_poses and metric_poses (= slam_poses with the translation multiplied by the scale; the poses of the
rerun, to which the scale belongs), the scale, the per-frame scales and their statistics; and one line per recording in
<pipeline_dir>/manifest_metric_scale.jsonl (the durable record). natix_reality.ego.integrate_depth_scale merges the
work files into the result.npz of the recordings. Recordings that are integrated, scored or failed are skipped, so an
interrupted run is simply restarted; the exit code is non-zero if all workers died.

Run inside the container with the VGGT-SLAM and Depth-Anything-3 environment:
    srun --environment=<env> python3 -m natix_reality.ego.depth_scale --num_gpus 4 --workers_per_gpu 2
Needs the SLAM checkpoints in torch.hub's cache (as natix_reality.ego.batch) and the DA3Metric-Large weights (HF_HOME,
or network access to download them).
"""
import argparse
import csv
import json
import os
import queue as queue_mod
import random
import shutil
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

# open3d fails to load in the container ("cannot allocate memory in static TLS block") unless this is set before the
# worker processes are spawned.
os.environ.setdefault("GLIBC_TUNABLES", "glibc.rtld.optional_static_tls=4000000")

from natix_reality.config import DEPTH_SCALE  # noqa: E402
from natix_reality.paths import DATASET_ROOT, PIPELINE_DIR  # noqa: E402

DEFAULT_WORK_DIR = os.path.join(os.environ.get("SCRATCH", "/tmp"), "natix_metric_scale_work")
MANIFEST_NAME = "manifest_metric_scale.jsonl"


def candidate_recordings(args):
    """(video path, scale_reason) of every recording that needs a depth-based scale.

    These are the recordings the quality control routed to needs_metric_scale or needs_scale_check; recordings whose
    visual odometry diverged (ego_failed) are never scaled. Recordings whose scale is already merged into the
    result.npz are skipped (unless --force).
    """
    with open(args.qc_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row["route"] in ("needs_metric_scale", "needs_scale_check") and (
                    args.force or row.get("has_metric_scale") != "True"):
                yield f"{args.dataset_root.rstrip('/')}/{row['clip']}", row.get("scale_reason") or "needs_metric_scale"


def integration_state(pipeline_dir, dataset_root):
    """(integrated, refused) sets of video paths from the append-only log of integrate_depth_scale, the latest record
    per recording winning. integrated = merged into the result.npz; refused = the rerun did not reproduce the stored
    poses (estimating again would be refused again)."""
    integrated, refused = set(), set()
    log = Path(pipeline_dir) / "integration_log.jsonl"
    if log.exists():
        with open(log) as f:
            for line in f:
                r = json.loads(line)

                def video_of(inner):
                    return f"{str(dataset_root).rstrip('/')}/{r['session']}/{inner[:-len('/result.npz')]}.mp4"

                for inner, why in r.get("skipped", {}).items():
                    if why == "mismatch":
                        refused.add(video_of(inner))
                        integrated.discard(video_of(inner))
                for inner in r.get("updated_inner", []):
                    integrated.add(video_of(inner))
                    refused.discard(video_of(inner))
    return integrated, refused


def select_recordings(args):
    """Job dicts (video_path, rel, status) of the recordings to process, after all the skip rules."""
    dataset_root = Path(args.dataset_root)
    countries = set(args.countries) if args.countries else None
    pipeline_dir, work_dir = Path(args.pipeline_dir), Path(args.work_dir)
    # Recordings that failed before (e.g. too few usable frames) are not retried automatically, otherwise every rerun
    # would redo them. --retry_failed overrides.
    failed = set()
    prev_manifest = pipeline_dir / MANIFEST_NAME
    if prev_manifest.exists() and not args.retry_failed:
        with open(prev_manifest) as f:
            failed = {json.loads(line)["clip_id"] for line in f if line.strip() and not json.loads(line).get("ok")}
    integrated, refused = integration_state(pipeline_dir, dataset_root)
    if not args.retry_failed:
        failed |= refused
    jobs = []
    for video_path, status in candidate_recordings(args):
        if video_path in failed or (video_path in integrated and not args.force):
            continue
        video = Path(video_path)
        rel = video.relative_to(dataset_root)
        if countries is not None and rel.parts[0] not in countries:
            continue
        if args.num_shards > 1 and zlib.crc32(str(rel).encode()) % args.num_shards != args.shard:
            continue
        if not args.force and (work_dir / rel.with_suffix("") / "metric_scale.npz").exists():
            continue
        jobs.append({"video_path": str(video), "rel": str(rel.with_suffix("")), "status": status})
    if args.shuffle:
        random.Random(0).shuffle(jobs)
    return jobs[:args.limit] if args.limit else jobs


def read_pcd_xyz(path, stride):
    """x,y,z of a binary PCD (fields x y z rgb, float32 each), every `stride`-th point."""
    with open(path, "rb") as f:
        n = 0
        while True:
            line = f.readline()
            if line.startswith(b"POINTS"):
                n = int(line.split()[1])
            if line.startswith(b"DATA"):
                assert b"binary" in line, "expected a binary PCD"
                break
        data = np.fromfile(f, dtype=np.float32, count=n * 4).reshape(n, 4)
    return np.ascontiguousarray(data[::stride, :3])


def estimate_scale(slam_poses, frame_ids, points_xyz, frames_dir, K, undistort, metric_model, n_frames):
    """Median ratio of metric depth to odometry depth over `n_frames` evenly spaced keyframes.

    K = (fx, fy, cx, cy, width, height) of the rectified images, the geometry the odometry ran in. Returns the
    statistics of the per-frame scales and the array of (frame_id, scale, n_pixels) rows."""
    import cv2
    import torch

    fx0, fy0, cx0, cy0, w0, _ = K
    map1, map2, roi, undistort_frame = undistort
    P = torch.from_numpy(points_xyz).cuda()

    _, first = np.unique(frame_ids, return_index=True)
    first = np.sort(first)  # a frame at a submap boundary appears twice
    sel = first[np.linspace(0, len(first) - 1, min(n_frames, len(first))).round().astype(int)]

    per_frame = []
    for k in sel:
        img = cv2.imread(str(Path(frames_dir) / f"frame_{int(frame_ids[k]):05d}.jpg"))
        if img is None:
            continue
        img = cv2.cvtColor(undistort_frame(img, map1, map2, roi), cv2.COLOR_BGR2RGB)
        pred = metric_model.inference([img], process_res=504)
        H, W = pred.depth.shape[1:]
        sc = W / w0
        fx, fy, cx, cy = fx0 * sc, fy0 * sc, cx0 * sc, cy0 * sc
        metric = pred.depth[0] * ((fx + fy) / 2) / 300.0
        sky = pred.sky[0] > 0.3 if pred.sky is not None else np.zeros((H, W), bool)

        w2c = torch.from_numpy(np.linalg.inv(slam_poses[k]).astype(np.float32)).cuda()
        pc = P @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        ok = z > 0.05
        zs = torch.where(ok, z, torch.ones_like(z))
        u = torch.round(fx * pc[:, 0] / zs + cx).long()
        v = torch.round(fy * pc[:, 1] / zs + cy).long()
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        D = torch.full((H * W,), float("inf"), device="cuda")
        D.scatter_reduce_(0, (v * W + u)[ok], z[ok], reduce="amin")  # nearest point per pixel
        D = D.view(H, W).cpu().numpy()

        rows = np.arange(H)[:, None] < DEPTH_SCALE.bottom_crop_fraction * H
        m = np.isfinite(D) & ~sky & (metric < DEPTH_SCALE.max_depth_m) & rows
        if m.sum() < 200:
            continue
        per_frame.append((int(frame_ids[k]), float(np.median(metric[m] / D[m])), int(m.sum())))
    if len(per_frame) < DEPTH_SCALE.min_frames:
        raise RuntimeError(f"only {len(per_frame)} usable frames (< {DEPTH_SCALE.min_frames})")
    s = np.array([p[1] for p in per_frame])
    stats = {"scale": float(np.median(s)), "scale_p25": float(np.percentile(s, 25)),
             "scale_p75": float(np.percentile(s, 75)), "n_frames_used": len(s)}
    stats["scale_rel_iqr"] = (stats["scale_p75"] - stats["scale_p25"]) / stats["scale"]
    return stats, np.array(per_frame)


def worker(gpu_id, cfg, job_q, res_q):
    """Process jobs from `job_q` on one GPU; one result dict per job goes to `res_q`."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(cfg["cpu_threads"])
    import torch
    from depth_anything_3.api import DepthAnything3

    from natix_reality.ego import frames as frame_prep
    from natix_reality.ego.odometry import pipeline
    from natix_reality.ego.odometry.params import SlamParams
    from natix_reality.ego.undistort import load_undistort_maps, undistort_frame
    torch.set_num_threads(cfg["cpu_threads"])

    # the default SLAM settings of the batch run
    params = SlamParams()
    backend = pipeline.build_backend(params, "cuda")
    metric_model = DepthAnything3.from_pretrained(cfg["metric_checkpoint"]).to("cuda")

    while True:
        job = job_q.get()
        if job is None:
            break
        t0 = time.time()
        work_dir = Path(cfg["scratch_dir"]) / "work" / job["rel"]
        res = {"clip_id": job["video_path"], "gpu": gpu_id, "prev_status": job["status"]}
        try:
            video = Path(job["video_path"])
            rec = {
                "video_path": video, "out_dir": work_dir, "frames_dir": work_dir / "frames",
                "camera_meta": frame_prep.resolve_camera_meta(video),
            }
            if rec["camera_meta"] is None:
                raise RuntimeError("no_calibration: no usable FIXED_METADATA.json for this recording")
            rec, err = frame_prep.extract_one(rec, cfg["fps"], cfg["ffmpeg_threads"])
            if err:
                raise RuntimeError(f"frame extraction failed: {err}")
            if rec.get("fixed_intrinsics_str") is None:
                raise RuntimeError(f"undistortion failed: {rec.get('undistort_warning')}")

            pipeline.run_video(
                params, backend, rec["image_folder"], str(work_dir / "result.npz"), str(video), cfg["fps"],
                fixed_intrinsics=rec["fixed_intrinsics_str"], undistort_maps_path=rec["undistort_maps_path"],
                dense_log=True)

            z = np.load(work_dir / "result.npz")
            frame_ids, slam_poses = z["frame_ids"], z["slam_poses"]
            fx, fy, cx, cy, w, h = (float(x) for x in rec["fixed_intrinsics_str"].split(","))
            map1, map2, roi = load_undistort_maps(rec["undistort_maps_path"])
            points = read_pcd_xyz(work_dir / "result_points.pcd", cfg["pcd_stride"])
            stats, per_frame = estimate_scale(
                slam_poses, frame_ids, points, rec["frames_dir"], (fx, fy, cx, cy, w, h),
                (map1, map2, roi, undistort_frame), metric_model, cfg["n_frames"])

            # the estimator settings are stored with the scale (integrate_depth_scale)
            stats.update(model=cfg["metric_checkpoint"], n_frames_requested=cfg["n_frames"],
                         pcd_stride=cfg["pcd_stride"], process_res=504)
            metric_poses = slam_poses.copy()
            metric_poses[:, :3, 3] *= stats["scale"]
            final_dir = Path(cfg["work_dir"]) / job["rel"]
            final_dir.mkdir(parents=True, exist_ok=True)
            tmp = final_dir / f".metric_scale.{os.getpid()}.npz"
            np.savez(tmp, frame_ids=frame_ids, slam_poses=slam_poses, metric_poses=metric_poses,
                     extraction_fps=z["extraction_fps"], video=np.asarray(str(video)),
                     scale=np.asarray(stats["scale"]), per_frame_scale=per_frame,
                     stats_json=np.asarray(json.dumps(stats)), prev_gps_status=np.asarray(job["status"]))
            os.replace(tmp, final_dir / "metric_scale.npz")
            res.update(ok=True, **stats)
        except Exception:
            res.update(ok=False, error=traceback.format_exc()[-2000:])
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)  # frames, temporary result and point cloud
        res["seconds"] = time.time() - t0
        res_q.put(res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline_dir", default=PIPELINE_DIR,
                    help="Durable records: manifest_metric_scale.jsonl (written), integration_log.jsonl (read)")
    ap.add_argument("--work_dir", default=DEFAULT_WORK_DIR,
                    help="Transient per-recording metric_scale.npz files that integrate_depth_scale merges into "
                         "result.npz; safe to delete once integrated")
    ap.add_argument("--qc_csv", default=f"{PIPELINE_DIR}/clip_qc.csv", help="Output of natix_reality.ego.quality")
    ap.add_argument("--dataset_root", default=DATASET_ROOT)
    ap.add_argument("--countries", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="Only the first N selected recordings (testing)")
    ap.add_argument("--shuffle", action="store_true", help="Shuffle the selection (with --limit: a random sample)")
    ap.add_argument("--shard", type=int, default=0, help="This job's shard index (with --num_shards)")
    ap.add_argument("--num_shards", type=int, default=1, help="Split the recordings across this many independent jobs")
    ap.add_argument("--force", action="store_true", help="Redo recordings that already have a metric_scale.npz")
    ap.add_argument("--retry_failed", action="store_true",
                    help="Also retry recordings that previously failed (ok=false in the output manifest)")
    ap.add_argument("--num_gpus", type=int, default=4)
    ap.add_argument("--workers_per_gpu", type=int, default=1)
    ap.add_argument("--cpu_threads_per_worker", type=int, default=None)
    ap.add_argument("--ffmpeg_threads", type=int, default=0)
    ap.add_argument("--fps", type=float, default=10.0, help="Must match the fps of the batch run")
    ap.add_argument("--n_frames", type=int, default=50, help="Keyframes per recording to compare depth on")
    ap.add_argument("--pcd_stride", type=int, default=3, help="Use every Nth point of the dense cloud")
    ap.add_argument("--metric_checkpoint", default="depth-anything/DA3METRIC-LARGE")
    ap.add_argument("--scratch_dir", default="/dev/shm/natix_reality_depth_scale",
                    help="Node-local scratch for frames and the temporary dense point cloud (~0.5 GB per recording)")
    args = ap.parse_args()

    jobs = select_recordings(args)
    print(f"{len(jobs)} recordings to process", flush=True)
    if not jobs:
        return
    Path(args.pipeline_dir).mkdir(parents=True, exist_ok=True)
    Path(args.work_dir).mkdir(parents=True, exist_ok=True)

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    job_q, res_q = ctx.Queue(), ctx.Queue()
    n_workers = args.num_gpus * args.workers_per_gpu
    cfg = dict(vars(args))
    cfg["cpu_threads"] = args.cpu_threads_per_worker or max(1, (os.cpu_count() or 1) // (n_workers + 1))
    for job in jobs:
        job_q.put(job)
    for _ in range(n_workers):
        job_q.put(None)
    workers = [ctx.Process(target=worker, args=(g, cfg, job_q, res_q))
               for g in range(args.num_gpus) for _ in range(args.workers_per_gpu)]
    for w in workers:
        w.start()

    done = n_ok = 0
    crashed = False
    with open(Path(args.pipeline_dir) / MANIFEST_NAME, "a") as mf:
        while done < len(jobs):
            try:
                res = res_q.get(timeout=10)
            except queue_mod.Empty:
                if not any(w.is_alive() for w in workers):
                    print("[WARN] all workers exited; unfinished recordings will be retried on rerun",
                          file=sys.stderr, flush=True)
                    crashed = True
                    break
                continue
            done += 1
            n_ok += bool(res["ok"])
            mf.write(json.dumps(res) + "\n")
            mf.flush()
            tag = f"scale={res['scale']:.2f}" if res["ok"] else "FAIL"
            print(f"[{done}/{len(jobs)}] {tag} gpu{res['gpu']} {res['seconds']:.0f}s {res['clip_id']}", flush=True)
            if not res["ok"]:
                print(res["error"], file=sys.stderr, flush=True)
    for w in workers:
        w.join(timeout=30)
    print(f"Done. {n_ok}/{done} succeeded. Manifest: {Path(args.pipeline_dir) / MANIFEST_NAME}")
    if crashed:
        sys.exit(1)  # non-zero: the batch job resubmits instead of treating the stage as finished


if __name__ == "__main__":
    main()
