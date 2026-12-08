"""Download the base checkpoints onto the pod, pinned to a revision, file by file, and verify every
file against scripts/runpod/models.lock.json (sha256 of the copies the Mac baselines used).

    uv run python scripts/runpod/fetch_models.py [--dest data/models]

Downloads only the files in the lock (for Julia-1, not its native router build artifacts). Exits
non-zero if any file is missing or its hash differs, so the pod never benches a different model."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

LOCK = Path(__file__).with_name("models.lock.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(dest: Path, files: dict) -> list[str]:
    bad = []
    for rel, digest in files.items():
        p = dest / rel
        if not p.is_file():
            bad.append(f"missing {p}")
        elif sha256(p) != digest:
            bad.append(f"sha256 mismatch {p}")
    return bad


def fetch(name: str, spec: dict, root: Path) -> None:
    from huggingface_hub import snapshot_download
    dest = root / name
    if dest.exists() and not verify(dest, spec["files"]):
        print(f"{name}: already present and verified")
        return
    sub = spec["subfolder"]
    patterns = [f"{sub}/{rel}" if sub else rel for rel in spec["files"]]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=patterns, local_dir=tmp)
        src = Path(tmp) / sub if sub else Path(tmp)
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        for rel in spec["files"]:
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src / rel), dest / rel)
    bad = verify(dest, spec["files"])
    if bad:
        sys.exit(f"{name}: verification FAILED\n  " + "\n  ".join(bad))
    print(f"{name}: {spec['repo']}@{spec['revision'][:8]}/{sub} -> {dest} ({len(spec['files'])} files verified)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=Path("data/models"))
    args = ap.parse_args(argv)
    args.dest.mkdir(parents=True, exist_ok=True)
    for name, spec in json.loads(LOCK.read_text()).items():
        fetch(name, spec, args.dest)


if __name__ == "__main__":
    main()
