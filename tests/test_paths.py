"""The folder layout of natix_reality/paths.py and of slurm/paths.sh agree, and `.env` works the same in both."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NAMES = ["DATA_ROOT", "DATASET_ROOT", "SEGMENT_MANIFEST", "OSM_EXTRACTS", "TRAJ_ROOT", "RELEASE_ROOT", "OSM_DATA",
         "MAP_IMAGES_ROOT", "AERIAL_ROOT", "MODEL_CACHE", "WORK_DIR", "PIPELINE_DIR"]
LAYOUT = ("DATA_ROOT", "DATASET_ROOT", "SEGMENT_MANIFEST", "OSM_EXTRACTS", "TRAJ_ROOT", "RELEASE_ROOT", "OSM_DATA",
          "MAP_IMAGES_ROOT", "AERIAL_ROOT", "MODEL_CACHE", "WORK_DIR")


def clean_env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if k not in NAMES}
    return {**env, "ENV_FILE": str(tmp_path / "none.env"), "REPO_DIR": str(REPO), "PYTHONPATH": str(REPO), **extra}


def from_python(tmp_path, **env):
    code = "from natix_reality import paths; " + "; ".join(f"print(paths.{n})" for n in NAMES)
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=clean_env(tmp_path, **env),
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return dict(zip(NAMES, out))


def from_bash(tmp_path, **env):
    script = f'source "{REPO}/slurm/paths.sh"; ' + "; ".join(f'echo "${n}"' for n in NAMES)
    out = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=clean_env(tmp_path, **env),
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return dict(zip(NAMES, out))


def test_defaults_agree_and_sit_under_the_data_root(tmp_path):
    py, sh = from_python(tmp_path), from_bash(tmp_path)
    assert py == sh
    root = os.path.realpath(tmp_path / "data")
    assert os.path.realpath(py["DATA_ROOT"]) == root
    for name in LAYOUT[1:]:
        assert os.path.realpath(py[name]).startswith(root + os.sep), name


def test_data_root_moves_everything_and_single_locations_can_be_overridden(tmp_path):
    env = dict(DATA_ROOT="/d", TRAJ_ROOT="/elsewhere/traj")
    py, sh = from_python(tmp_path, **env), from_bash(tmp_path, **env)
    assert py == sh
    assert py["RELEASE_ROOT"] == "/d/release" and py["TRAJ_ROOT"] == "/elsewhere/traj"
    assert py["PIPELINE_DIR"] == "/elsewhere/traj/_pipeline"


def test_env_file_is_read_by_both_and_the_environment_wins(tmp_path):
    env_file = tmp_path / "my.env"
    env_file.write_text('# a comment\nDATA_ROOT="/from/file"\nRELEASE_ROOT=/release/file\nOSM_DATA=/osm/file\n')
    kw = dict(ENV_FILE=str(env_file), OSM_DATA="/osm/env")
    py, sh = from_python(tmp_path, **kw), from_bash(tmp_path, **kw)
    assert py == sh
    assert py["DATA_ROOT"] == "/from/file" and py["RELEASE_ROOT"] == "/release/file"
    assert py["OSM_DATA"] == "/osm/env"
    assert py["DATASET_ROOT"] == "/from/file/dataset"
