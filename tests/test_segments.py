"""Reader of the segment manifest (natix_reality/segments.py): the input column names become the pipeline's names."""
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
from natix_reality import segments  # noqa: E402


def write_manifest(path):
    t = pa.table({
        "sample_id": ["a_0", "a_1", "b_0"],
        "source_video_path": ["Austria/s1/10-00-00/FRONT_FOLDER/a.mp4"] * 2 + ["Latvia/s2/11-00-00/FRONT_FOLDER/b.mp4"],
        "sample_index": [0, 1, 0],
        "start_frame": [0, 120, 0],
        "start_s": [0.0, 5.0, 0.0],
        "other": [1, 2, 3],
    })
    pq.write_table(t, path)


def test_read_segments_renames_the_columns(tmp_path):
    f = tmp_path / "m.parquet"
    write_manifest(f)
    recs = segments.read_segments(f)
    assert recs[1] == dict(segment_id="a_1", video="Austria/s1/10-00-00/FRONT_FOLDER/a.mp4", segment_index=1,
                           start_frame=120, start_s=5.0)
    assert len(recs) == 3


def test_source_videos_unique_and_filtered(tmp_path):
    f = tmp_path / "m.parquet"
    write_manifest(f)
    assert len(segments.source_videos(f)) == 2
    assert segments.source_videos(f, ["Latvia"]) == ["Latvia/s2/11-00-00/FRONT_FOLDER/b.mp4"]
