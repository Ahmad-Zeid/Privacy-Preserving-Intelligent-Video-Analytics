"""Validate a JSONL file against a contract.

python -m contracts.validate tracks path/to/tracks.jsonl
python -m contracts.validate ownership path/to/ownership.jsonl
python -m contracts.validate events path/to/events.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel, ValidationError

from contracts.schemas import RECORD_TYPES


def iter_records(kind: str, path: str | Path) -> Iterator[BaseModel]:
    """Yield parsed records; raises ValueError with the line number on the first bad line."""
    model = RECORD_TYPES[kind]
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield model.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as e:
                raise ValueError(f"{path}:{lineno}: {e}") from e


def validate_file(kind: str, path: str | Path) -> int:
    """Return the number of valid records; raise ValueError on the first invalid one."""
    return sum(1 for _ in iter_records(kind, path))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("kind", choices=sorted(RECORD_TYPES))
    p.add_argument("path")
    args = p.parse_args(argv)
    try:
        n = validate_file(args.kind, args.path)
    except ValueError as e:
        print(f"INVALID {e}", file=sys.stderr)
        return 1
    print(f"OK {args.path}: {n} {args.kind} records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
