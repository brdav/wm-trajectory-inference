"""Render the aerial image of every segment that has a map image.

The aerial image has the same crop and resolution as the map image (384 x 384 m square centred on the vehicle,
heading up, 0.5 m per pixel, see render.py) and is cut from the orthophoto tile cache of fetch.py. One image is
rendered for every record of the map index (<maps>/index*.jsonl) at that record's lat/lon/heading, so image <i> of the
map images and of the aerial images show the same ground.

A segment gets no aerial image when its region has no open orthophoto source ("no_source") or when more than
--max-missing of the crop lies outside the covered area ("no_imagery"). Crops with at most that uncovered fraction are
kept: the uncovered part is black and the record stores the fraction as `missing`. Each record also lists the orthophoto
`sources` that contributed pixels (for the attribution, see sources.ATTRIBUTION and LICENSES.md).

Output (to keep the file count low, the images go into one stored zip per country folder and month):
  <out>/<folder>/<YYYY-MM>.zip   images <date>/<session>/<time>_s<idx>.<ext> (the stem of the map image entry;
                                 sessions without a date folder: <folder>/all.zip, <session>/<time>_s<idx>.<ext>),
                                 index.jsonl (one record per image), unavailable.jsonl (segments without an image)
  <out>/summary<shard>.jsonl     one line per finished zip: image count, reasons for missing images, sources used

Zips are written to .part and renamed, so a finished zip is final and a rerun skips it (a killed job loses at most the
zips in progress). Bundles with more than --chunk segments are rendered in chunks by several workers
(<zip>.chunk<k>-<hash> files, kept if the job is killed and reused on the rerun) and merged into the final zip, so one
big (folder, month) does not occupy a single core for an hour. After adding sources for a region, --redo-regions
re-renders only the zips that list unavailable segments of that region (the summary then has a second line for them, the
later one counts).

  python3 -m natix_reality.aerial.run --maps <map output dir> --cache <tile cache> --out <dir> [--countries Switzerland]
"""
import argparse
import collections
import glob
import hashlib
import json
import multiprocessing as mp
import random
import re
import zipfile
from pathlib import Path

import cv2

from natix_reality import paths
from natix_reality.aerial.render import AerialRenderer
from natix_reality.aerial.sources import sources_of
from natix_reality.config import AERIAL_IMAGES

DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
KEYS = ("image", "segment_id", "segment_index", "recording", "lat", "lon", "heading_deg", "region")   # of a map record
_state = {}


def split_entry(image: str) -> tuple[str, str, str]:
    """'<folder>/<date>/<session>.zip::<time>_s0000.webp' -> (folder, 'YYYY-MM', '<date>/<session>/<time>_s0000').

    Sessions without a date folder ('<folder>/<session>.zip::...') go into one bundle 'all' per folder."""
    zname, name = image.split("::")
    parts = zname[:-4].split("/")
    k = next((i for i, p in enumerate(parts) if DATE.match(p)), None)
    if k is None:
        return "/".join(parts[:-1]), "all", parts[-1] + "/" + name.rsplit(".", 1)[0]
    return "/".join(parts[:k]), parts[k][:7], "/".join(parts[k:]) + "/" + name.rsplit(".", 1)[0]


def _init(cache, ext, quality, max_missing):
    cv2.setNumThreads(1)
    _state.update(cache=cache, ext=ext, quality=quality, max_missing=max_missing, renderers={})


def _renderer(region):
    """The renderer of a region's sources (cached per worker); None if the region has no source."""
    r = _state["renderers"]
    if region not in r:
        srcs = sources_of(region)
        r[region] = AerialRenderer(_state["cache"], srcs) if srcs else None
    return r[region]


def _encode(rgb):
    """Encode an RGB image as webp or jpeg (per --format)."""
    bgr = rgb[:, :, ::-1]
    if _state["ext"] == ".webp":
        return cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, _state["quality"]])[1].tobytes()
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, _state["quality"]])[1].tobytes()


def _jsonl(rows):
    return "".join(json.dumps(x) + "\n" for x in rows)


def _render_into(zp_part, recs):
    """Render `recs` into the stored zip `zp_part` (images, index.jsonl, unavailable.jsonl).

    Returns (index records, unavailable records, Counter of sources used)."""
    index, unavailable, srcs = [], [], collections.Counter()
    with zipfile.ZipFile(zp_part, "w", zipfile.ZIP_STORED) as zf:
        for rec in recs:
            _, _, stem = split_entry(rec["image"])
            r = _renderer(rec["region"])
            if r is None:
                unavailable.append(dict(osm_image=rec["image"], segment_id=rec["segment_id"], region=rec["region"],
                                        reason="no_source"))
                continue
            img, missing, names = r.render(rec["lat"], rec["lon"], rec["heading_deg"])
            if missing > _state["max_missing"]:
                unavailable.append(dict(osm_image=rec["image"], segment_id=rec["segment_id"], region=rec["region"],
                                        reason="no_imagery", missing=round(missing, 3)))
                continue
            name = stem + _state["ext"]
            zf.writestr(name, _encode(img))
            index.append(dict(image=name, osm_image=rec["image"], segment_id=rec["segment_id"],
                              segment_index=rec["segment_index"], recording=rec["recording"], lat=rec["lat"],
                              lon=rec["lon"], heading_deg=rec["heading_deg"], region=rec["region"], sources=names,
                              missing=round(missing, 3)))
            srcs.update(names)
        zf.writestr("index.jsonl", _jsonl(index))
        zf.writestr("unavailable.jsonl", _jsonl(unavailable))
    return index, unavailable, srcs


def _summary(out, zp, index, unavailable, srcs):
    """Summary record of a finished zip."""
    return dict(zip=str(zp.relative_to(out)), images=len(index),
                unavailable=dict(collections.Counter(u["reason"] for u in unavailable)), sources=dict(srcs))


def process_bundle(job):
    """Render a whole (folder, month) into <out>/<folder>/<month>.zip, or one chunk of a big one into
    <zip>.chunk<k>-<hash> (merged into the final zip by merge_bundle once all its chunks are there).

    Returns a summary dict."""
    out, folder, month, recs = job["out"], job["folder"], job["month"], job["records"]
    zp = Path(out) / folder / f"{month}.zip"
    if zp.exists() and not job.get("redo"):
        return dict(zip=str(zp.relative_to(out)), skipped_existing=True)
    zp.parent.mkdir(parents=True, exist_ok=True)
    recs.sort(key=lambda r: r["image"])                                      # consecutive segments share tiles
    if "chunk" in job:
        tag = hashlib.sha1(f"{len(recs)}:{recs[0]['image']}:{recs[-1]['image']}".encode()).hexdigest()[:8]
        cz = zp.with_name(f"{zp.name}.chunk{job['chunk']}-{tag}")
        if not cz.exists():                                                   # a finished chunk is reused
            part = cz.with_name(cz.name + ".part")
            _render_into(part, recs)
            part.replace(cz)
        return dict(zip=str(zp.relative_to(out)), chunk=job["chunk"], chunk_file=str(cz))
    part = zp.with_name(zp.name + ".part")
    index, unavailable, srcs = _render_into(part, recs)
    part.replace(zp)
    return _summary(out, zp, index, unavailable, srcs)


def merge_bundle(job):
    """Concatenate the chunk zips of one big (folder, month) into the final zip (images are copied as they are) and
    delete the chunks."""
    out, zp, chunks = job["out"], Path(job["out"]) / job["zip"], [Path(c) for c in job["chunks"]]
    part = zp.with_name(zp.name + ".part")
    index, unavailable, srcs = [], [], collections.Counter()
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as zf:
        for c in chunks:
            with zipfile.ZipFile(c) as cf:
                for name in cf.namelist():
                    if name == "index.jsonl":
                        index += [json.loads(ln) for ln in cf.read(name).decode().splitlines()]
                    elif name == "unavailable.jsonl":
                        unavailable += [json.loads(ln) for ln in cf.read(name).decode().splitlines()]
                    else:
                        zf.writestr(name, cf.read(name))
        zf.writestr("index.jsonl", _jsonl(index))
        zf.writestr("unavailable.jsonl", _jsonl(unavailable))
    for x in index:
        srcs.update(x["sources"])
    part.replace(zp)
    for c in chunks:
        c.unlink()
    return _summary(out, zp, index, unavailable, srcs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", default=paths.map_images_dir(),
                    help="map output dir (index*.jsonl, one record per map image)")
    ap.add_argument("--cache", default=str(Path(paths.AERIAL_ROOT) / "tiles"), help="tile cache written by fetch.py")
    ap.add_argument("--out", default=str(Path(paths.AERIAL_ROOT) / "images"), help="folder of the aerial images")
    ap.add_argument("--countries", nargs="*",
                    help="only these country folders of the dataset, e.g. Switzerland 'United States/Nevada'")
    ap.add_argument("--limit", type=int, help="random subset of this many records per bundle (test)")
    ap.add_argument("--format", choices=["webp", "jpg"], default="webp")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--max-missing", type=float, default=AERIAL_IMAGES.max_missing_fraction,
                    help="largest uncovered fraction of a crop that is still written")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--redo-regions", nargs="*", default=[],
                    help="re-render the existing zips that list segments of these regions as unavailable "
                         "(after adding sources for them)")
    ap.add_argument("--chunk", type=int, default=6000,
                    help="bundles with more segments are rendered in chunks of this size in parallel")
    ap.add_argument("--shard", default="0/1", help="i/N: only zips with hash(folder, month) %% N == i (Slurm array)")
    a = ap.parse_args()

    si, sn = (int(v) for v in a.shard.split("/"))
    tag = "" if sn == 1 else f".shard{si}of{sn}"
    bundles = collections.defaultdict(list)
    n_all = 0
    for f in sorted(glob.glob(f"{a.maps}/index*.jsonl")):
        with open(f) as fh:
            for ln in fh:
                rec = json.loads(ln)
                folder, month, _ = split_entry(rec["image"])
                if a.countries and not any(folder == c or folder.startswith(c + "/") for c in a.countries):
                    continue
                n_all += 1
                if int(hashlib.sha1(f"{folder}:{month}".encode()).hexdigest(), 16) % sn == si:
                    bundles[(folder, month)].append({k: rec[k] for k in KEYS})
    if a.limit:
        for k, v in bundles.items():
            bundles[k] = random.Random(0).sample(v, min(a.limit, len(v)))
    redo = set()
    if a.redo_regions:                                                      # zips with unavailable segments there
        for (f, m) in bundles:
            zp = Path(a.out) / f / f"{m}.zip"
            if zp.exists():
                with zipfile.ZipFile(zp) as zf:
                    if any(json.loads(ln)["region"] in a.redo_regions
                           for ln in zf.read("unavailable.jsonl").decode().splitlines()):
                        redo.add((f, m))
        print(f"redo: {len(redo)} existing zips list unavailable segments in {a.redo_regions}", flush=True)
    jobs, need = [], {}
    for (f, m), r in bundles.items():
        if len(r) <= a.chunk:
            jobs.append(dict(out=a.out, folder=f, month=m, records=r, redo=(f, m) in redo))
            continue
        r.sort(key=lambda x: x["image"])
        parts = [r[i:i + a.chunk] for i in range(0, len(r), a.chunk)]
        need[(f, m)] = dict(n=len(parts), files=[], zip=str((Path(f) / f"{m}.zip")))
        jobs += [dict(out=a.out, folder=f, month=m, records=p, chunk=k, redo=(f, m) in redo)
                 for k, p in enumerate(parts)]
    jobs.sort(key=lambda j: -len(j["records"]))                             # biggest first: the long ones start early
    print(f"{n_all} records, shard {si}/{sn}: {len(bundles)} zips ({len(need)} rendered in chunks), {len(jobs)} jobs, "
          f"{sum(len(j['records']) for j in jobs)} segments", flush=True)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    tot, srcs, un = 0, collections.Counter(), collections.Counter()
    pending = []
    with open(Path(a.out) / f"summary{tag}.jsonl", "a") as summ, \
            mp.Pool(a.workers, initializer=_init, initargs=(a.cache, ".webp" if a.format == "webp" else ".jpg",
                                                            a.quality, a.max_missing)) as pool:
        def record(s):
            nonlocal tot
            summ.write(json.dumps(s) + "\n")
            summ.flush()
            tot += s.get("images", 0)
            srcs.update(s.get("sources", {}))
            un.update(s.get("unavailable", {}))
            print(f"  zip {s['zip']}  images so far {tot}  unavailable {dict(un)}", flush=True)

        for i, s in enumerate(pool.imap_unordered(process_bundle, jobs, chunksize=1), 1):
            if "chunk" in s:
                key = next(k for k in need if str(Path(k[0]) / f"{k[1]}.zip") == s["zip"])
                need[key]["files"].append(s["chunk_file"])
                if len(need[key]["files"]) == need[key]["n"]:                # all chunks there: merge in the pool
                    merge = dict(out=a.out, zip=s["zip"], chunks=sorted(need[key]["files"]))
                    pending.append(pool.apply_async(merge_bundle, (merge,)))
            elif not s.get("skipped_existing"):
                record(s)
            if i % 25 == 0:
                print(f"  jobs {i}/{len(jobs)}", flush=True)
        for p in pending:
            record(p.get())
    print(f"done: {tot} images in {a.out}; unavailable {dict(un)}; images per source {dict(srcs)}")


if __name__ == "__main__":
    main()
