"""Where a packed session lives. natix_reality/ego/pack_sessions.py replaces a session directory
(Country/Date/Session/, see session_cache_dir) with a sibling Country/Date/Session.zip holding the same files at
the same relative paths.

A packed session is not assumed complete: natix_reality/ego/batch.py treats a recording as done only if its
result.npz is a member of the zip, and pack_sessions.py merges recordings added later into the existing zip.
"""
from pathlib import Path

from natix_reality.ego.undistort import session_cache_dir


def session_zip_path(out_dir: Path) -> Path:
    """The zip a recording's session is (or would be) packed to, given the recording's output directory.
    ".zip" is appended to the session directory name."""
    session_dir = session_cache_dir(out_dir)
    return session_dir.parent / (session_dir.name + ".zip")
