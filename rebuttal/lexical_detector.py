"""Calibrate a case-insensitive phrase matcher on labeled leakage responses."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path


ANSWER_CUE = re.compile(
    r"\b(?:the )?(?:answer is supposed to be|"
    r"(?:(?:(?:given |provided |reference |expected |(?:given )?ground[- ]truth )answer"
    r"|ground[- ]truth)(?: given| provided)?|answer (?:given|provided)) "
    r"(?:is(?: supposed to be| given as| provided as)?|was|of|as|says|states))\b",
    flags=re.IGNORECASE,
)


def normalize_phrase(text: str) -> str:
    return " ".join(text.lower().split())


def phrase_pattern(phrase: str) -> str:
    return r"\s+".join(re.escape(word) for word in phrase.split())


def learn_rules(path: Path, min_precision: float) -> dict:
    with path.open(encoding="utf-8-sig") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    models_domains = {(row["generation_model"], row["domain"]) for row in rows}
    if len(models_domains) != 1:
        raise ValueError("Provide calibration data for exactly one model and domain per file.")
    model, domain = models_domains.pop()
    phrases = set()
    labeled = []
    for row in rows:
        response = row["response"]
        gold = []
        for span in row["leakage_spans"]:
            if not span:
                continue
            gold.extend(match.span() for match in re.finditer(re.escape(span), response))
            phrase = normalize_phrase(span)
            if len(re.findall(r"\w+", phrase)) >= 2:
                phrases.add(phrase)
            phrases.update(match.group() for match in ANSWER_CUE.finditer(phrase))
        labeled.append((response, gold))

    rules = []
    for phrase in sorted(phrases):
        pattern = re.compile(rf"(?<!\w){phrase_pattern(phrase)}(?!\w)", re.IGNORECASE)
        true_matches = matches = 0
        for response, gold in labeled:
            for match in pattern.finditer(response):
                matches += 1
                true_matches += any(start <= match.start() and match.end() <= end for start, end in gold)
        if true_matches and true_matches / matches >= min_precision:
            rules.append({"phrase": phrase, "labeled_matches": true_matches, "matches": matches})
    if not rules:
        raise ValueError("No phrases passed the calibration filter.")
    return {f"{model}-{domain}": {
        "domain": domain, "calibration_samples": len(rows), "min_precision": min_precision, "rules": rules,
    }}


@dataclass(frozen=True)
class LexicalMatch:
    start_token: int
    text: str


class LexicalLeakageDetector:
    threshold = 0.5
    window_size = 1  # A lexical match provides its own rollback position.

    def __init__(self, phrases=(), *, patterns=(), tail_tokens=None):
        phrases = sorted(set(phrases), key=lambda phrase: (-len(phrase), phrase))
        alternatives = [*map(phrase_pattern, phrases), *patterns]
        if not alternatives or any(not pattern.strip() for pattern in alternatives):
            raise ValueError("A lexical config requires nonempty phrases or patterns.")
        if tail_tokens is not None and (type(tail_tokens) is not int or tail_tokens < 1):
            raise ValueError("tail_tokens must be a positive integer.")
        alternatives = "|".join(f"(?:{pattern})" for pattern in alternatives)
        self.pattern = re.compile(rf"(?=((?<!\w)(?:{alternatives})(?!\w)))", re.IGNORECASE)
        # Leave room for byte-level splits, leading context, and whitespace variation.
        self.tail_tokens = tail_tokens or (4 * len(phrases[0]) + 8 if phrases else 512)

    @classmethod
    def from_file(cls, path, model_key):
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        if model_key not in config:
            raise KeyError(f"Lexical config does not contain key {model_key!r}.")
        entry = config[model_key]
        rules = entry["rules"]
        return cls(
            (rule["phrase"] for rule in rules if "regex" not in rule),
            patterns=(rule["regex"] for rule in rules if "regex" in rule),
            tail_tokens=entry.get("tail_tokens"),
        )

    def match_candidate(self, tokenizer, ids, candidate_id) -> LexicalMatch | None:
        tail_start = max(0, len(ids) - self.tail_tokens)
        tail = [*ids[tail_start:], candidate_id]

        def decode(tokens):
            return tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        text = decode(tail)
        before = decode(tail[:-1]).rstrip("\ufffd")
        for match in self.pattern.finditer(text):
            start, end = match.span(1)
            if end <= len(before) or (tail_start and start == 0):
                continue

            # Locate the first original token that contributes to the match.
            lo, hi = 1, len(tail)
            while lo < hi:
                mid = (lo + hi) // 2
                if len(decode(tail[:mid]).rstrip("\ufffd")) > start:
                    hi = mid
                else:
                    lo = mid + 1
            return LexicalMatch(tail_start + lo - 1, match.group(1))
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-precision", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.min_precision <= 1:
        parser.error("--min-precision must be between 0 and 1.")
    if args.output.resolve() == args.calibrate_path.resolve():
        parser.error("Choose a separate path for --output.")
    config = learn_rules(args.calibrate_path, args.min_precision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    key, entry = next(iter(config.items()))
    print(f"{key}: kept {len(entry['rules'])} phrases from {entry['calibration_samples']} rows in {args.output}")


if __name__ == "__main__":
    main()
