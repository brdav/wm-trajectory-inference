"""BatchRun's recording feeder (natix_reality/ego/batch.py): a failing selection must end the feed, not hang the run."""
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")
from natix_reality.ego import batch as batch


def make_run(recordings):
    run = batch.BatchRun(SimpleNamespace(fps=10, ffmpeg_threads=0), recordings, {}, Path("."))
    run.extract_slot = threading.Semaphore(100)
    return run


class InlinePool:
    """Stands in for the extraction thread pool: runs submitted work immediately."""
    def submit(self, fn, *a):
        from concurrent.futures import Future
        f = Future()
        f.set_result(("recording", None))
        return f


def drain(q):
    items = []
    while not q.empty():
        items.append(q.get())
    return items


def test_feeder_failure_still_sends_sentinel():
    def recordings():
        raise FileNotFoundError("segment manifest missing")
        yield  # unreachable; makes this a generator like recordings_to_process

    run = make_run(recordings())
    run._feed(InlinePool())
    assert drain(run.extract_done_q) == [None]
    assert "segment manifest missing" in run.feeder_error


def test_feeder_submits_every_recording_then_sentinel(monkeypatch):
    monkeypatch.setattr(batch, "extract_one", lambda r, fps, threads: (r, None))
    recordings = [{"camera_meta": {"fx": 1}}, {"camera_meta": None}, {"camera_meta": {"fx": 1}}]
    run = make_run(iter(recordings))
    run._feed(InlinePool())
    items = drain(run.extract_done_q)
    assert items[-1] is None and len(items) == 4
    assert run.submitted == 3 and (run.fixed_count, run.shared_count) == (2, 1)
    assert run.feeder_error is None
