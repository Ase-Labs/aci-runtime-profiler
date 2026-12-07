from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

EXCLUDE_DIRS = {
    ".runtime",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".git",
    ".venv",
    "venv",
    "env",
    "build",
    "dist",
    "htmlcov",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".log"}
EXCLUDE_FILES = {".coverage", "admin_token.txt", "settings.json", "requirements-dev.txt"}
EXCLUDE_PATTERNS = {
    ("data", "experience_db.json"),
    ("data", "known_combinations.json"),
    ("data", "profile_memory.json"),
    ("data", "workload_session_state.json"),
    ("data", "workload_sessions.custom.json"),
    ("data", "session_experience_db.json"),
    ("data", "orchestrator_state.json"),
    ("data", "slot_experience_db.json"),
}


def is_excluded(path: Path, root: Path | None = None) -> bool:
    rel_parts = path.relative_to(root).parts if root and path.is_absolute() else path.parts
    if any(part in EXCLUDE_DIRS for part in rel_parts):
        return True
    if path.name in EXCLUDE_FILES:
        return True
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return True
    if tuple(rel_parts[-2:]) in EXCLUDE_PATTERNS:
        return True
    return False


def copy_to_staging(root: Path, staging_root: Path) -> Path:
    project_stage = staging_root / root.name
    for path in sorted(root.rglob("*")):
        if is_excluded(path, root):
            continue
        rel = path.relative_to(root)
        dst = project_stage / rel
        if path.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
    # Keep runtime dirs present without shipping runtime data.
    for dirname in ["data", "logs"]:
        d = project_stage / dirname
        d.mkdir(parents=True, exist_ok=True)
        (d / ".gitkeep").touch()
    return project_stage


def build_zip(root: Path, out: Path) -> None:
    root = root.resolve()
    out = out.resolve()
    if out.exists():
        out.unlink()
    with tempfile.TemporaryDirectory(prefix="aci_release_") as tmp:
        staging = Path(tmp)
        project_stage = copy_to_staging(root, staging)
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(project_stage.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(staging))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a clean ACI release zip from a staging copy.")
    parser.add_argument("--root", default=".", help="Project root")
    parser.add_argument("--out", required=True, help="Output zip path")
    args = parser.parse_args()
    build_zip(Path(args.root).resolve(), Path(args.out).resolve())


if __name__ == "__main__":
    main()
