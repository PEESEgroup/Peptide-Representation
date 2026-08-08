from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
failures = []
for path in sorted(ROOT.rglob("*.py")):
    try:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    except (SyntaxError, UnicodeError) as exc:
        failures.append(f"{path.relative_to(ROOT)}: {exc}")

if failures:
    raise SystemExit("Python syntax failures:\n" + "\n".join(failures))
print(f"Parsed {sum(1 for _ in ROOT.rglob('*.py'))} Python files successfully.")

