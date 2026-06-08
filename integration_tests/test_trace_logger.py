"""
Quick smoke test for TraceLogger + inference wiring.
No API calls — uses mock models.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
from trace_logger import TraceLogger
from inference import InferenceEngine
from search.mcts import PolicySkeleton, ValueSkeleton, ProbabilitySkeleton


class MockPolicy(PolicySkeleton):
    def __init__(self):
        self.n = 0
        self.steps = [
            ("CREATE(answer)",              0.9, False, None, "", []),
            ("GOAL(answer, is, complete)",  0.9, False, None, "", []),
            ("FACT(verdict, is, correct)",  0.9, False, None, "", []),
            ("FACT(answer, is, complete)",  0.9, False, None, "", []),
        ]
    def propose(self, state, k, remaining_budget=None):
        r = self.steps[self.n % len(self.steps)]
        self.n += 1
        return [r]

class MockValue(ValueSkeleton):
    def evaluate(self, state, jp, ms, n, remaining_budget=None):
        return 0.5

class MockProb(ProbabilitySkeleton):
    def score(self, state, candidate):
        return 0.9, 0.1

class MockGenerator:
    def make_generator_fn(self, goal_line, capture_log_probs=False):
        self.last_log_probs = []
        def fn(artifact_id, state):
            return f"Generated content for {artifact_id}"
        return fn


def test_trace_logger_wiring():
    print("\n=== Test: TraceLogger wiring ===")

    with tempfile.TemporaryDirectory() as tmp:
        engine = InferenceEngine(
            policy=MockPolicy(),
            value=MockValue(),
            probability=MockProb(),
            generator=MockGenerator(),
            max_llm_calls=20,
            k=1,
        )

        with TraceLogger(log_dir=tmp, run_name="smoke_test") as logger:
            result = engine.run("Is X correct?", trace_logger=logger)

        # Check result
        assert hasattr(result, 'success'), "result missing success"
        assert hasattr(result, 'joint_p'), "result missing joint_p"
        assert hasattr(result, 'llm_calls_used'), "result missing llm_calls_used"
        print(f"  result.success={result.success} joint_p={result.joint_p:.3f} calls={result.llm_calls_used}")

        # Check logger captured steps
        assert len(logger._runs) == 1, f"Expected 1 run, got {len(logger._runs)}"
        run = logger._runs[0]
        assert run.question == "Is X correct?"
        assert len(run.steps) > 0, "No steps captured"
        assert len(run.iters) > 0, "No iters captured"
        print(f"  steps captured: {len(run.steps)}")
        print(f"  iters captured: {len(run.iters)}")

        # Check scores computed
        assert isinstance(run.scores, dict), "scores not computed"
        assert "CREATE_used" in run.scores
        assert "GENERATE_called" in run.scores
        print(f"  scores: {run.scores}")

        # Check JSONL saved
        import json, glob
        jsonl_files = glob.glob(os.path.join(tmp, "traces_*.jsonl"))
        assert len(jsonl_files) == 1, f"Expected 1 jsonl file, got {len(jsonl_files)}"
        with open(jsonl_files[0]) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        assert len(lines) == 1, f"Expected 1 jsonl entry, got {len(lines)}"
        entry = lines[0]
        assert entry["question"] == "Is X correct?"
        assert "steps" in entry
        assert "wm_final" in entry
        assert "scores" in entry
        print(f"  JSONL entry keys: {list(entry.keys())}")

        # Check txt log saved
        txt_files = glob.glob(os.path.join(tmp, "debug_*.txt"))
        assert len(txt_files) == 1
        with open(txt_files[0]) as f:
            content = f.read()
        assert "Is X correct?" in content
        print(f"  txt log size: {len(content)} chars")

        logger.print_batch_summary()

    print("  ✓ All assertions passed")


if __name__ == "__main__":
    test_trace_logger_wiring()
    print("\nAll tests passed.")