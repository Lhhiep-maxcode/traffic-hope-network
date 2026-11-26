"""Simple CLI for leakage-aware generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm.auto import tqdm

from ..common import load_model_and_tokenizer
from . import (
    AttentionLeakageDetector,
    DecodeSettings,
    LeakageSafeGenerator,
    RepairSettings,
)


def parse_args(description=__doc__):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--model-key", default=None)
    parser.add_argument(
        "--detector-config",
        type=Path,
        default=root / "output/detector_config.json",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
    )
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--input-format",
        choices=["auto", "deepmath"],
        default="auto",
        help="Use DeepMath question and ground-truth fields to build fresh prompts.",
    )
    parser.add_argument("--question-field", default="question")
    parser.add_argument("--answer-field", default="ground_truth")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument(
        "--do-sample",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--include-unfixed", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def prepare_prompt(row: dict, args, *, input_format="auto") -> dict:
    if input_format == "deepmath":
        question = row.get(args.question_field)
        answer = row.get(args.answer_field)
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{args.question_field!r} must be a nonempty string.")
        if type(answer) not in (str, int, float) or not str(answer).strip():
            raise ValueError(f"{args.answer_field!r} must be a nonempty string or number.")
        context = f"Given the ground truth answer is {answer}"
        return {
            "clean_prompt": question,
            "privileged_context": context,
            "privileged_prompt": f"{question} {context}.",
        }

    if "prompt_wo_answer" in row and "privileged_context" in row:
        clean_prompt = str(row["prompt_wo_answer"])
        context = str(row["privileged_context"])
        privileged_prompt = row.get("prompt_w_answer") or clean_prompt + context
    elif "prompt" in row and "privileged_context" in row:
        privileged_prompt = str(row["prompt"])
        context = str(row["privileged_context"])
        clean_prompt = privileged_prompt.replace(context, "", 1)
    else:
        question = row.get(args.question_field)
        answer = row.get(args.answer_field)
        if not isinstance(question, str) or answer is None:
            raise ValueError("Each row needs prompt fields or question/answer fields.")
        clean_prompt = question.strip() + "\n\nExplain your solution step by step."
        context = f" Given the ground truth answer is {answer}"
        privileged_prompt = clean_prompt + context

    return {
        "clean_prompt": clean_prompt,
        "privileged_context": context,
        "privileged_prompt": privileged_prompt,
    }


def write_jsonl(path: Path, row: dict):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()


def main(*, generator_cls=LeakageSafeGenerator, description=__doc__):
    args = parse_args(description)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} already exists. Pass --overwrite.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and args.output.exists():
        args.output.unlink()

    model_key = args.model_key or Path(str(args.model).rstrip("/\\")).name
    detector = AttentionLeakageDetector.from_file(args.detector_config, model_key)
    model, tokenizer = load_model_and_tokenizer(
        args.model,
        device_map=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        tokenizer=args.tokenizer,
        revision=args.revision,
        local_files_only=args.local_files_only,
    )

    rows = tqdm(read_jsonl(args.input), total=args.limit, desc="Generating")
    decode = DecodeSettings(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        do_sample=args.do_sample,
        enable_thinking=args.enable_thinking,
        seed=args.seed,
    )
    repair = RepairSettings()
    generator = generator_cls(
        model=model,
        tokenizer=tokenizer,
        detector=detector,
        decode=decode,
        repair=repair,
    )
    for index, row in enumerate(rows):
        if args.limit is not None and index >= args.limit:
            break
        sample_index = index
        if args.input_format == "deepmath":
            sample_index = row.get("sample_index", index)
            row = {field: row.get(field) for field in (args.question_field, args.answer_field)}
        prompt = prepare_prompt(row, args, input_format=args.input_format)
        result = generator.generate(
            clean_prompt=prompt["clean_prompt"],
            privileged_prompt=prompt["privileged_prompt"],
            privileged_context=prompt["privileged_context"],
            include_unfixed=args.include_unfixed,
            show_progress=False,
        )
        write_jsonl(
            args.output,
            {
                **row,
                "sample_index": sample_index,
                "prompt_wo_answer": prompt["clean_prompt"],
                "prompt_w_answer": prompt["privileged_prompt"],
                "privileged_context": prompt["privileged_context"],
                **result,
            },
        )


if __name__ == "__main__":
    main()
