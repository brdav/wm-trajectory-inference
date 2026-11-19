"""Checksum handling of the model downloader (natix_reality/weights.py). CPU only, no network."""
import pytest

from natix_reality import weights


def test_valid_file_is_kept(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"model")
    dest = tmp_path / "hub" / "checkpoints" / "m.bin"
    weights.fetch_checkpoint(src.as_uri(), weights.sha256(src), dest)
    assert dest.read_bytes() == b"model"
    src.write_bytes(b"changed at the source")
    weights.fetch_checkpoint(src.as_uri(), weights.sha256(dest), dest)  # already valid: not downloaded again
    assert dest.read_bytes() == b"model"


def test_checksum_mismatch_leaves_no_file(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"model")
    dest = tmp_path / "m.bin"
    with pytest.raises(RuntimeError, match="checksum"):
        weights.fetch_checkpoint(src.as_uri(), "0" * 64, dest)
    assert not dest.exists() and not list(tmp_path.glob("*.part"))


def test_pinned_values_are_well_formed():
    assert len(weights.DINOV2_COMMIT) == 40
    for _, digest in weights.CHECKPOINTS.values():
        assert len(digest) == 64
