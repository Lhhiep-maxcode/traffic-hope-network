"""Switch permanently to answer-blind generation after the first leakage detection."""

from RIGOR.rigor.generation.core import LeakageSafeGenerator
from RIGOR.rigor.generation.generate import main as run_generation


class AnswerBlindSwitchGenerator(LeakageSafeGenerator):
    @property
    def active_branch(self):
        return self.clean if self.repair_events else self.privileged

    def output_ids(self):
        return self.active_branch.generated_ids

    def finished(self):
        return (
            self.active_branch.finished
            or len(self.output_ids()) >= self.decode.max_new_tokens
        )

    def _restore_repair_prefix(self, prefix: list[int]):
        self.privileged.past_key_values = None
        self.privileged.next_logits = None
        self.clean.restore_prefix(prefix, require_logits=True)

    def _accept_replacement(self, token_id: int):
        self.clean.accept(token_id, self.clean.forward_token(token_id))

    def step(self):
        if self.repair_events:
            return None if self.finished() else self.clean.step()
        return super().step()

    def generate_batch(self, prompts, *, include_unfixed=False):
        from .batching import generate_answer_blind_batch

        return generate_answer_blind_batch(self, prompts, include_unfixed=include_unfixed)


def main():
    run_generation(generator_cls=AnswerBlindSwitchGenerator, description=__doc__)


if __name__ == "__main__":
    main()
