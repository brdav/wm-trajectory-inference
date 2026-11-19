"""Reader for the segment manifest: the list of recordings the pipeline processes.

The manifest (parquet, one row per five-second segment) lives at natix_reality.paths.SAMPLE_MANIFEST. Its
`source_video_path` column names the recording each segment was cut from, as a path relative to the dataset root
(Country/.../<session>/<HH-MM-SS>/FRONT_FOLDER/FRONT_<timestamp>.mp4). The pipeline processes whole recordings,
so the work list is the set of unique source videos in the manifest. The dataset tree is never walked.

natix_reality/ego/batch.py (what to process) and natix_reality/ego/pack_sessions.py (which sessions are
complete) both read the manifest through this module.
"""
from pathlib import Path

from natix_reality.paths import SAMPLE_MANIFEST

VIDEO_COLUMN = "source_video_path"


def source_videos(manifest_path=SAMPLE_MANIFEST, countries=None) -> list[str]:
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
