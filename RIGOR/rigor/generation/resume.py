"""Read completed generation rows and recover an interrupted JSONL append."""

import json
from dataclasses import dataclass
from pathlib import Path


PROMPT_FIELDS = ("prompt_wo_answer", "prompt_w_answer", "privileged_context")


def prompt_identity(row):
    return tuple(row[field] for field in PROMPT_FIELDS)


@dataclass(frozen=True)
class OutputTail:
    truncate_at: int | None = None
    needs_newline: bool = False

    def repair(self, path: Path):
        if self.truncate_at is not None:
            with path.open("r+b") as output:
                output.truncate(self.truncate_at)
            print(f"Removed an incomplete final JSONL line from {path}.")
        elif self.needs_newline:
            with path.open("ab") as output:
                output.write(b"\n")


def read_completed(path: Path):
    completed = {}
    tail = OutputTail()
    if not path.exists():
        return completed, tail

    offset = 0
    with path.open("rb") as source:
        for line_number, line in enumerate(source, 1):
            start = offset
            offset += len(line)
            terminated = line.endswith(b"\n")
            if not terminated:
                tail = OutputTail(needs_newline=True)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if not terminated:
                    return completed, OutputTail(truncate_at=start)
                raise ValueError(f"Invalid JSONL in {path} at line {line_number}.") from exc

            if (
                not isinstance(row, dict)
                or type(row.get("sample_index")) not in (str, int)
                or not all(isinstance(row.get(field), str) for field in (*PROMPT_FIELDS, "text"))
                or not isinstance(row.get("token_ids"), list)
            ):
                raise ValueError(f"Expected a generated row in {path} at line {line_number}.")
            sample_index = row["sample_index"]
            if sample_index in completed:
                raise ValueError(f"Duplicate sample_index {sample_index!r} in {path}.")
            completed[sample_index] = prompt_identity(row)
    return completed, tail
