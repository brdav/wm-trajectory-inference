"""Reader for the segment manifest: the list of recordings the pipeline processes and their five-second segments.

The manifest (parquet, one row per segment) lives at natix_reality.paths.SEGMENT_MANIFEST. It is made outside this
repository; its column names are the only place where the old "sample" naming survives, and this module is the only
place that reads them. Columns used:
  sample_id          id of the segment                              -> `segment_id`
  source_video_path  the recording the segment was cut from, as a path relative to the dataset root
                     (Country/.../<session>/<HH-MM-SS>/FRONT_FOLDER/FRONT_<timestamp>.mp4)   -> `video`
  sample_index       index of the segment within its recording      -> `segment_index`
  start_frame        first frame of the segment in the recording's video   -> `start_frame`
  start_s            start of the segment in seconds on the video's clock   -> `start_s`
The pipeline processes whole recordings, so the work list of the ego stages is the set of unique source videos in
the manifest (`source_videos`). The dataset tree is never walked.

natix_reality/ego/batch.py (what to process) and natix_reality/ego/pack_sessions.py (which sessions are
complete) read the recordings, natix_reality/map_images/run.py the segments, through this module.
"""
from pathlib import Path

from natix_reality.paths import SEGMENT_MANIFEST

VIDEO_COLUMN = "source_video_path"
# manifest column -> key of the records of read_segments
_SEGMENT_COLUMNS = {"sample_id": "segment_id", "source_video_path": "video", "sample_index": "segment_index",
                    "start_frame": "start_frame", "start_s": "start_s"}


def source_videos(manifest_path=SEGMENT_MANIFEST, countries=None) -> list[str]:
    """Unique source videos of the manifest as dataset-relative path strings, in order of first appearance.

    manifest_path: a parquet file, or a hive-partitioned parquet directory (.../country=<name>/part.parquet).
    countries: optional iterable of country names (first path component) to keep.
    """
    import pyarrow.dataset as ds

    path = Path(manifest_path)
    dataset = ds.dataset(str(path), format="parquet", partitioning="hive" if path.is_dir() else None)
    if VIDEO_COLUMN not in dataset.schema.names:
        raise ValueError(f"{manifest_path} has no '{VIDEO_COLUMN}' column (columns: {dataset.schema.names})")
    seen = {}
    for batch in dataset.to_batches(columns=[VIDEO_COLUMN]):
        for v in batch.column(0).to_pylist():
            if v is not None and v not in seen:
                seen[v] = None
    keep = set(countries) if countries else None
    return [v for v in seen if keep is None or v.split("/", 1)[0] in keep]


def read_segments(manifest_path=SEGMENT_MANIFEST) -> list[dict]:
    """All segments of the manifest as dicts with the keys segment_id, video (the manifest's source_video_path, as
    stored), segment_index, start_frame, start_s, in file order."""
    import pyarrow.parquet as pq

    table = pq.read_table(str(manifest_path), columns=list(_SEGMENT_COLUMNS))
    columns = [table[c].to_pylist() for c in _SEGMENT_COLUMNS]
    keys = list(_SEGMENT_COLUMNS.values())
    return [dict(zip(keys, values)) for values in zip(*columns)]
