from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_EXTENSIONS = {".pt", ".pth", ".ckpt", ".safetensors", ".dcd", ".xtc", ".trr", ".tpr"}
FORBIDDEN_PATTERNS = [
    re.compile(r"C:\\Users\\", re.I),
    re.compile(r"D:\\1PostDoc", re.I),
    re.compile(r"/home/wtj/", re.I),
    re.compile(r"P1_CARGO", re.I),
    re.compile(r"BEGIN (?:RSA |OPENSSH )?PRIVATE KEY"),
]


def release_files():
    return [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]


def test_no_large_or_binary_scientific_artifacts():
    for path in release_files():
        assert path.stat().st_size < 50 * 1024 * 1024, path
        assert path.suffix.lower() not in FORBIDDEN_EXTENSIONS, path


def test_no_personal_paths_or_private_example_ids():
    for path in release_files():
        if path.resolve() == Path(__file__).resolve():
            continue
        if path.suffix.lower() not in {".py", ".ps1", ".sh", ".md", ".txt", ".json", ".yml", ".yaml", ".csv"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in FORBIDDEN_PATTERNS:
            assert not pattern.search(text), f"{path}: {pattern.pattern}"


def test_required_release_files_exist():
    required = [
        "README.md",
        "requirements.txt",
        "environment.yml",
        "docs/MANUSCRIPT_CODE_MAP.md",
        "docs/DATA_AND_CHECKPOINTS.md",
        "manifests/source_file_manifest.csv",
    ]
    for relative in required:
        path = ROOT / relative
        assert path.is_file() and path.stat().st_size > 0, path



if __name__ == "__main__":
    test_no_large_or_binary_scientific_artifacts()
    test_no_personal_paths_or_private_example_ids()
    test_required_release_files_exist()
    print("Release integrity checks passed.")
