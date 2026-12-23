"""Environment fingerprint for reproducibility (plan section C6)."""
from __future__ import annotations

import hashlib
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

REPO = Path(__file__).resolve().parents[3]


#: The top-level folders whose untracked files make a run's code differ from its commit (NT-158 (1)): the code, the
#: scripts, the configs and the plugins. An untracked file anywhere else (a run directory under ``runs/``, a scratch
#: note) does not change what a run computes, so it does not mark the run dirty.
SOURCE_DIRS = ("src", "scripts", "configs", "plugins")


def _dirty(repo: Path) -> bool:
    """Whether the working tree differs from HEAD in a way that can change a run: any change to a tracked file (staged
    or not, a staged new file included), or an untracked file under :data:`SOURCE_DIRS`. Ignored files never count.
    One ``git status`` call (about 0.1 s on this repository, NT-158)."""
    out = subprocess.check_output(["git", "status", "--porcelain=v1", "-z", "--untracked-files=normal"], cwd=repo,
                                  stderr=subprocess.DEVNULL)
    entries = out.split(b"\0")
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:].decode("utf-8", "replace")
        if status[:1] in (b"R", b"C"):
            i += 1                       # a rename or copy: the next entry is its source path
        if status != b"??":
            return True                  # a tracked file changed, or a new file is staged
        if path.split("/", 1)[0] in SOURCE_DIRS:
            return True
    return False


def git_sha(repo: Optional[Path] = None) -> str:
    """Short HEAD sha, with '-dirty' when the run's code may differ from that commit (:func:`_dirty`): a tracked file
    changed or staged, or an untracked file under src, scripts, configs or plugins (NT-158; untracked run directories
    under ``runs/`` do not count)."""
    repo = repo or REPO
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True,
                                      stderr=subprocess.DEVNULL).strip()
        return sha + ("-dirty" if _dirty(repo) else "")
    except Exception:
        return "nogit"


def fingerprint(include_devices: bool = True) -> Dict[str, object]:
    """Versions, CUDA build, devices, git state and a HASHED hostname (never the raw name)."""
    import numpy
    import pandas
    import sklearn

    info: Dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "sklearn": sklearn.__version__,
        "git": git_sha(),
        "host_sha1": hashlib.sha1(socket.gethostname().encode()).hexdigest()[:12],
    }
    try:
        import tensorflow as tf

        build = tf.sysconfig.get_build_info()
        info.update({"tensorflow": tf.__version__, "cuda_build": build.get("cuda_version"),
                     "cudnn_build": build.get("cudnn_version")})
        if include_devices:
            info["gpus"] = [d.name for d in tf.config.list_physical_devices("GPU")]
    except Exception:
        info["tensorflow"] = None
    return info
