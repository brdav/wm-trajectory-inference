#!/usr/bin/env python3
"""Pack finished recording sessions into one zip each, to save inodes on the shared filesystem.

Replaces each Country/Date/Session/ directory under --out_root with a sibling Country/Date/Session.zip holding the
same files at the same relative paths. Packing is archival: code that reads a recording's result.npz by path
must read it from the zip afterwards. natix_reality/ego/batch.py finds a recording's result inside the zip and
does not reprocess it.

Sessions and their recordings come from the segment manifest (natix_reality/segments.py), the same list that
natix_reality/ego/batch.py processes. A session is packed only when
  1. it is complete: every recording of the session has a result.npz, loose or already inside the session zip;
  2. it is quiet: nothing under it was modified in the last --min_age_days days (a guard against packing a
     session a running batch still writes to; the job script passes 0 right after its batch has finished).

If the session already has a zip and a loose session directory has appeared next to it (recordings processed
later), the loose files are merged into a new verified zip that replaces the old one; same-named members are
taken from the loose directory. A session with a zip and no loose directory is skipped. Sessions are
independent, so invocations for disjoint --countries can run concurrently.

Usage (dry run first, packing deletes the original directory once its zip is verified):
    python3 -m natix_reality.ego.pack_sessions --dry_run
    python3 -m natix_reality.ego.pack_sessions --min_age_days 0 [--countries Switzerland Croatia]

Appends one record per packed session to <out_root>/packed_sessions.jsonl.
"""
import argparse
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

from natix_reality.paths import DATASET_ROOT, SEGMENT_MANIFEST, TRAJ_ROOT
from natix_reality.segments import source_videos


def _group_by_session(dataset_root, out_root, countries, segment_manifest):
    """Group the manifest's source videos by session (two parents above the FRONT_FOLDER, mirrored into out_root,
    see natix_reality.ego.undistort.session_cache_dir). Returns {session_out_dir: [video paths]}."""
    dataset_root = Path(dataset_root)
    sessions = {}
    for rel in source_videos(segment_manifest, countries):
        video_path = dataset_root / rel
        session_out_dir = Path(out_root) / video_path.parents[2].relative_to(dataset_root)
        sessions.setdefault(session_out_dir, []).append(video_path)
    return sessions


def _is_complete(video_paths, dataset_root, out_root, zip_path=None):
    """Every video has a result.npz, loose in out_root or (if the session already has a zip) inside it."""
    zip_names = None
    if zip_path is not None and zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zip_names = set(zf.namelist())
    for video_path in video_paths:
        rel = video_path.relative_to(dataset_root)
        recording_out_dir = Path(out_root) / rel.with_suffix("")
        if (recording_out_dir / "result.npz").exists():
            continue
        if zip_names is not None and (Path(*rel.parts[-3:]).with_suffix("") / "result.npz").as_posix() in zip_names:
            continue
        return False
    return True


def _is_quiet(session_dir, min_age_days):
    """True if no file under session_dir was modified within the last min_age_days days."""
    cutoff = time.time() - min_age_days * 86400
    for dirpath, _, filenames in os.walk(session_dir):
        for fname in filenames:
            if os.path.getmtime(os.path.join(dirpath, fname)) > cutoff:
                return False
    return True


def _pack_one(session_dir):
    """Zip session_dir's subtree (archive paths relative to session_dir) to a sibling Session.zip, verify it, then
    remove the directory. An existing Session.zip is merged: members also present loose are taken from the
    loose directory, the others are kept. Returns (zip_path, n_files_in_zip, merged)."""
    files = sorted(p for p in session_dir.rglob("*") if p.is_file())
    loose = {str(p.relative_to(session_dir)): p for p in files}
    zip_path = session_dir.parent / (session_dir.name + ".zip")
    tmp_path = zip_path.with_name(zip_path.name + ".tmp")
    merged = zip_path.exists()

    # ZIP_STORED: result.npz and undistort_maps.npz are zip containers already, recompressing only costs CPU
    n_expected = len(loose)
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
        if merged:
            with zipfile.ZipFile(zip_path) as old:
                for info in old.infolist():
                    if info.filename not in loose:
                        zf.writestr(info.filename, old.read(info.filename))
                        n_expected += 1
        for arc, p in loose.items():
            zf.write(p, arcname=arc)

    with zipfile.ZipFile(tmp_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"corrupt member {bad!r} in freshly-written {tmp_path}")
        if len(zf.namelist()) != n_expected:
            raise RuntimeError(
                f"{tmp_path}: wrote {len(zf.namelist())} members, expected {n_expected}")

    # A crash between here and rmtree leaves the verified zip next to the intact directory; the next run merges
    # again (idempotent) and removes the directory. Data is never deleted without a verified archive.
    os.replace(tmp_path, zip_path)
    shutil.rmtree(session_dir)
    return zip_path, n_expected, merged


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_root", default=DATASET_ROOT,
                   help="Dataset root that the manifest's relative video paths are resolved against")
    p.add_argument("--out_root", default=TRAJ_ROOT,
                   help="Trajectories output root (--out_root of natix_reality.ego.batch)")
    p.add_argument("--segment_manifest", default=SEGMENT_MANIFEST,
                   help="Segment manifest (parquet) listing the recordings, i.e. what each session should contain")
    p.add_argument("--countries", nargs="+", default=None, help="Restrict to these country subdirs (default: all)")
    p.add_argument("--min_age_days", type=float, default=7.0,
                   help="Skip a session if anything under it was modified within this many days")
    p.add_argument("--limit", type=int, default=None, help="Stop after packing this many sessions (for testing)")
    p.add_argument("--dry_run", action="store_true",
                   help="Report what would be packed without writing or deleting anything")
    args = p.parse_args()

    out_root = Path(args.out_root)
    manifest_f = None if args.dry_run else open(out_root / "packed_sessions.jsonl", "a")

    sessions = _group_by_session(args.dataset_root, out_root, args.countries, args.segment_manifest)
    print(f"{len(sessions)} sessions found under --countries filter", flush=True)

    n_packed = n_merged = n_incomplete = n_busy = n_already = 0
    for session_out_dir, video_paths in sessions.items():
        zip_path = session_out_dir.parent / (session_out_dir.name + ".zip")
        if zip_path.exists() and not session_out_dir.is_dir():
            n_already += 1
            continue
        if not _is_complete(video_paths, args.dataset_root, out_root, zip_path):
            n_incomplete += 1
            continue
        if not session_out_dir.is_dir() or not _is_quiet(session_out_dir, args.min_age_days):
            n_busy += 1
            continue

        session_rel = str(session_out_dir.relative_to(out_root))
        will_merge = zip_path.exists()
        if args.dry_run:
            n_files = sum(1 for p in session_out_dir.rglob("*") if p.is_file())
            print(f"[dry_run] would {'merge into the existing zip of' if will_merge else 'pack'} {session_rel} "
                  f"({n_files} loose files, {len(video_paths)} recordings)", flush=True)
            n_packed += 1
            n_merged += will_merge
        else:
            zp, n_files, merged = _pack_one(session_out_dir)
            n_packed += 1
            n_merged += merged
            print(f"[{n_packed}] {'merged into' if merged else 'packed'} {session_rel} -> {zp.name} "
                  f"({n_files} files)", flush=True)
            manifest_f.write(json.dumps({
                "session": session_rel, "zip_path": str(zp), "n_files": n_files, "merged": merged,
                "n_recordings": len(video_paths), "packed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }) + "\n")
            manifest_f.flush()

        if args.limit and n_packed >= args.limit:
            break

    if manifest_f is not None:
        manifest_f.close()
    print(f"done: packed {n_packed} (of which merged into an existing zip: {n_merged}), already-packed {n_already}, "
          f"incomplete {n_incomplete}, too-recent/missing {n_busy}", flush=True)


if __name__ == "__main__":
    main()
