# Answer-Blind Continuation Baseline

This baseline follows RIGOR up to the first detection, using the same prompt,
sampler, and calibrated attention detector. When the detector triggers, the
baseline rejects that candidate and drops the same local suffix that RIGOR
would roll back. It rebuilds the decoding cache from the answer-blind prompt
and the retained output prefix, then generates the entire remaining response
from that branch. If no candidate triggers the detector, the entire response
comes from the privileged branch.

Install the RIGOR dependencies with `python -m pip install -e ./RIGOR` and
run from the repository root. Set `--model-key` to the exact entry in your
configuration for the model and domain you are testing.

```bash
python -m rebuttal.generate_answer_blind \
  --input RIGOR/examples/data/math/test_detector.jsonl \
  --output rebuttal/output/qwen3-4b-math-answer-blind.jsonl \
  --model Qwen/Qwen3-4B \
  --model-key Qwen3-4B-math \
  --detector-config /path/to/detector_config_new.json \
  --max-new-tokens 2048 \
  --seed 42
```

For a smoke run, use `RIGOR/examples/detector_config.json` and add `--limit 1`.
For the rebuttal runs, use the same prompts, model revision, detector config,
decoding settings, seed, and output token budget as in the RIGOR run.

The [RIGOR generation input and output formats](../RIGOR/README.md#leakage-safe-generation)
apply to this baseline. The `fixed` field contains the baseline response.
`repair_events` is empty when no switch occurs. Otherwise, its single event
records `detected_index` for the rejected candidate and `start_index` for the
first answer-blind token. Both indices are zero-based. The event logs the first
replacement token, and every output token from `start_index` onward is sampled
from the answer-blind branch.
