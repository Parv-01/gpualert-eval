from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

MIN_GPUALERT = (0, 1, 6)
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def _parse(v: str) -> tuple:
    parts = []
    for p in v.split(".")[:3]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts + [0] * (3 - len(parts)))


def require_gpualert():
    try:
        from eval import gpualert_adapter  # noqa: F401
        import gpualert
    except ImportError as exc:
        raise SystemExit(
            "gpualert is not importable. Install it with "
            "`pip install -e ../gpualert` or `pip install \"gpualert>=0.1.6\"`."
        ) from exc
    found = getattr(gpualert, "__version__", "0")
    if _parse(found) < MIN_GPUALERT:
        need = ".".join(map(str, MIN_GPUALERT))
        raise SystemExit(
            f"gpualert {found} found at {Path(gpualert.__file__).parent}; "
            f"this harness needs {need} or newer. Upgrade before running."
        )
    return gpualert


def _git(path: Path) -> dict:
    def q(*args):
        try:
            return subprocess.run(
                ["git", "-C", str(path), *args],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip()
        except Exception:
            return ""

    commit = q("rev-parse", "HEAD")
    if not commit:
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(q("status", "--porcelain", "--", ".", ":(exclude)results"))}


def _sha256(path: Path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _gpu() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return out or "none"
    except Exception:
        return "none"


def start(name: str) -> dict:
    gpualert = require_gpualert()
    pkg_dir = Path(gpualert.__file__).resolve().parent
    receipt = {
        "experiment": name,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpualert": {
            "version": gpualert.__version__,
            "path": str(pkg_dir),
            "git": _git(pkg_dir.parent),
            "rules_sha256": _sha256(pkg_dir / "parse_errors.py"),
        },
        "eval_repo": _git(ROOT),
        "corpus_labels_sha256": _sha256(ROOT / "corpus" / "labels.jsonl"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "gpu": _gpu(),
        "argv": sys.argv,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
