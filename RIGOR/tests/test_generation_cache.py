from types import SimpleNamespace

import torch
from transformers import DynamicCache

from rigor.generation.core import DecodeBranch, DecodeSettings


def test_restore_prefix_drops_unaccepted_candidate_from_dynamic_cache():
    branch = DecodeBranch(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(eos_token_id=0, apply_chat_template=lambda *args, **kwargs: "Question"),
        user_prompt="Question",
        settings=DecodeSettings(),
    )
    branch._prompt_ids = torch.tensor([1, 2])
    branch.cache_length = 2
    branch.next_logits = torch.tensor([[0.0, 1.0]])
    cache = branch.past_key_values = DynamicCache()
    keys = torch.zeros(1, 1, 3, 2)
    cache.update(keys, keys.clone(), layer_idx=0)

    branch.restore_prefix([], require_logits=False)

    assert branch.past_key_values is cache
    assert cache.get_seq_length() == branch.cache_length == 2
    assert branch.generated_ids == []
    assert branch.next_logits.tolist() == [[0.0, 1.0]]
