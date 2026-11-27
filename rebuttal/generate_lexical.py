"""Use online lexical matches to trigger RIGOR's one-token clean repair."""

from RIGOR.rigor.generation.core import LeakageSafeGenerator
from RIGOR.rigor.generation.generate import main as run_generation

from .lexical_detector import LexicalLeakageDetector


class LexicalRepairGenerator(LeakageSafeGenerator):
    load_detector = staticmethod(LexicalLeakageDetector.from_file)

    def _configure_detector(self):
        self._match = None

    def _inspect_candidate(self, candidate_id):
        self._match = self.detector.match_candidate(self.tokenizer, self.output_ids(), candidate_id)
        return float(self._match is not None), None

    @staticmethod
    def _lexical_rollback_start(match, clean_branch):
        # The clean branch already contains the last committed replacement.
        return max(match.start_token, len(clean_branch.generated_ids))

    def _repair_start_index(self, detected_index):
        return self._lexical_rollback_start(self._match, self.clean)

    def start_repair(self, candidate_id, detector_score):
        super().start_repair(candidate_id, detector_score)
        self.repair_events[-1]["lexical_match"] = self._match.text

    def generate_batch(self, prompts, *, include_unfixed=False):
        from .lexical_batching import generate_lexical_batch

        return generate_lexical_batch(self, prompts, include_unfixed=include_unfixed)


def main():
    run_generation(generator_cls=LexicalRepairGenerator, description=__doc__)


if __name__ == "__main__":
    main()
