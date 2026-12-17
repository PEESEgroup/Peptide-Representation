"""Generate the release inventory from Git's index, or verify a checkout or archive."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "manifests/source_file_manifest.csv"
OUTPUT = ROOT / MANIFEST


def indexed():
    items = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT)
    entries = {}
    for record in items.rstrip(b"\0").split(b"\0"):
        meta, name = record.decode().split("\t", 1)
        mode, oid, stage = meta.split()
        if stage != "0" or mode not in {"100644", "100755"}:
            raise ValueError(f"Unexpected entry {name}")
        if name != MANIFEST:
            entries[name] = oid
    if "README.md" not in entries:
        raise ValueError("Run in the release repository")
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as git:
        for name, oid in sorted(entries.items()):
            git.stdin.write((oid + "\n").encode())
            git.stdin.flush()
            ref, kind, size = git.stdout.readline().split()
            if ref.decode() != oid or kind != b"blob":
                raise ValueError(name)
            data = git.stdout.read(int(size))
            if len(data) != int(size) or git.stdout.read(1) != b"\n":
                raise ValueError(f"Incomplete Git object {name}")
            yield name, data
        git.stdin.close()
        if git.wait():
            raise RuntimeError("Failed to read Git index")


def inventory():
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["package_path", "artifact_type", "category", "size_bytes", "sha256",
                     "release_status"])
    for name, data in indexed():
        path = Path(name)
        writer.writerow([name, path.suffix.lower().lstrip(".") or "file", path.parts[0],
                         len(data), hashlib.sha256(data).hexdigest(), "included"])
    return buf.getvalue()


def check():
    content = OUTPUT.read_text(encoding="utf-8")
    if (ROOT / ".git").exists() and inventory() != content:
        raise SystemExit("Index and manifest differ. Stage intended files and rebuild.")
    rows = list(csv.DictReader(io.StringIO(content)))
    if not rows:
        raise SystemExit("Empty manifest")
    for row in rows:
        path = (ROOT / row["package_path"]).resolve()
        if not path.is_relative_to(ROOT):
            raise SystemExit("Path outside repository")
        data = path.read_bytes()
        # Git can check out text files with Windows line endings.
        if hashlib.sha256(data).hexdigest() != row["sha256"] and b"\0" not in data:
            data = data.replace(b"\r\n", b"\n")
        if len(data) != int(row["size_bytes"]) or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise SystemExit(f"File differs from release manifest: {path}")
    print(f"Verified {len(rows)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check()
    else:
        OUTPUT.write_bytes(inventory().encode("utf-8"))

