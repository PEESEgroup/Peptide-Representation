from __future__ import annotations

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "manifests" / "source_file_manifest.csv"
SKIP = {OUTPUT.resolve()}
SKIP_TOP_LEVEL = {".git", "__pycache__"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def category(path: Path) -> str:
    return path.relative_to(ROOT).parts[0]


rows = []
for path in sorted(
    p
    for p in ROOT.rglob("*")
    if p.is_file()
    and p.resolve() not in SKIP
    and p.relative_to(ROOT).parts[0] not in SKIP_TOP_LEVEL
):
    relative = path.relative_to(ROOT).as_posix()
    rows.append(
        {
            "package_path": relative,
            "artifact_type": path.suffix.lower().lstrip(".") or "file",
            "category": category(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
            "release_status": "included",
        }
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} entries to {OUTPUT}")

