import json
import sys
from types import SimpleNamespace

import pytest
from filelock import FileLock

from rigor.generation import generate


def json_line(row):
    return json.dumps(row).encode("utf-8") + b"\n"


def setup_run(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "output.jsonl"
    rows = [{"question": f"Question {i}", "ground_truth": str(i), "sample_index": i} for i in (19, 7, 32)]
    source.write_bytes(b"".join(map(json_line, rows)))
    monkeypatch.setattr(sys, "argv", [
        "generate", "--input", str(source), "--output", str(output), "--model", "toy",
        "--input-format", "deepmath", "--resume",
    ])
    args = generate.parse_args()
    saved = []
    for i, row in enumerate(rows):
        fields, _ = generate.prepare_job(args, i, row)
        saved.append({**fields, "text": "old response", "token_ids": [1]})
    return output, saved


@pytest.mark.parametrize("tail", [b'{"text":"partial', b""])
def test_resumes_out_of_order_and_repairs_the_tail(tmp_path, monkeypatch, tail):
    output, saved = setup_run(tmp_path, monkeypatch)
    prefix = json_line(saved[2]) + json_line(saved[0])
    output.write_bytes(prefix + tail if tail else prefix[:-1])

    calls = []

    def complete(**kwargs):
        calls.append(kwargs["clean_prompt"])
        return {"text": "new response", "token_ids": [2]}

    monkeypatch.setattr(generate, "load_generator", lambda *args: SimpleNamespace(generate=complete))
    generate.main()
    assert calls == ["Question 7"]
    assert output.read_bytes().startswith(prefix)
    assert [row["sample_index"] for row in generate.read_jsonl(output)] == [32, 19, 7]

    def unexpected_load(*args):
        pytest.fail("Model loaded despite every row being complete")

    monkeypatch.setattr(generate, "load_generator", unexpected_load)
    generate.main()


def test_resume_rejects_mismatched_prompts_and_invalid_complete_lines(tmp_path, monkeypatch):
    output, saved = setup_run(tmp_path, monkeypatch)
    mismatch = json_line({**saved[0], "prompt_wo_answer": "a different question"})
    output.write_bytes(mismatch)
    with pytest.raises(ValueError, match="Saved prompts"):
        generate.main()
    assert output.read_bytes() == mismatch

    broken = json_line(saved[0]) + b'{"text":\n' + json_line(saved[2])
    output.write_bytes(broken)
    with pytest.raises(ValueError, match="at line 2"):
        generate.main()
    assert output.read_bytes() == broken


def test_resume_rejects_another_writer(tmp_path, monkeypatch):
    output, _ = setup_run(tmp_path, monkeypatch)
    with FileLock(str(output.resolve()) + ".lock", timeout=0):
        with pytest.raises(RuntimeError, match="Another generation run"):
            generate.main()
