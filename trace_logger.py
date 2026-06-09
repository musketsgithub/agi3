"""
TraceLogger — structured trace capture for PNSR human RL loop.

Captures per-step and per-run data during inference:
  - Every candidate proposed with tag, p, sigma
  - WM state at each search iteration
  - Final WM on success or failure
  - Per-run summary
  - Per-batch summary

Output:
  - JSONL file: one entry per run, directly usable as SFT training data
  - Human-readable summary printed to stdout
  - Full debug log tee'd to file

Usage:
    logger = TraceLogger(log_dir="logs")
    # Pass to InferenceEngine or patch into MCTS
    result = engine.run(question, trace_logger=logger)
    logger.finish_run(question, result)
    logger.print_batch_summary()
"""
from __future__ import annotations
import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class StepRecord:
    """One candidate proposal at one expansion step."""
    tag: str
    repr: str
    p: float
    sigma: float
    admitted: bool = True  # False if kernel rejected


@dataclass
class IterRecord:
    """One _run_search iteration."""
    calls_used: int
    calls_max: int
    terminal: bool
    leaf: bool
    value: float
    wm_len: int
    wm_snapshot: list[str]


@dataclass
class RunRecord:
    """One complete inference run."""
    question: str
    success: bool
    joint_p: float
    max_sigma: float
    calls_used: int
    calls_max: int
    artifact_id: Optional[str]
    answer: str
    wm_final: list[str]
    steps: list[StepRecord]
    iters: list[IterRecord]
    timestamp: str
    elapsed_s: float

    # Dimension scores for human RL tracking
    scores: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# TraceLogger
# ---------------------------------------------------------------------------

class TraceLogger:

    def __init__(self, log_dir: str = "logs", run_name: Optional[str] = None):
        os.makedirs(log_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        name = run_name or ts
        self.jsonl_path = os.path.join(log_dir, f"traces_{name}.jsonl")
        self.txt_path   = os.path.join(log_dir, f"debug_{name}.txt")
        self.log_dir    = log_dir

        # Current run state
        self._question: str = ""
        self._steps: list[StepRecord] = []
        self._iters: list[IterRecord] = []
        self._run_start: float = 0.0
        self._calls_max: int = 0

        # Batch state
        self._runs: list[RunRecord] = []

        # Open debug log
        self._txt_file = open(self.txt_path, "w", buffering=1)
        self._log(f"=== PNSR Trace Log: {name} ===\n")

    # -----------------------------------------------------------------------
    # Run lifecycle
    # -----------------------------------------------------------------------

    def start_run(self, question: str, calls_max: int):
        self._question = question
        self._steps = []
        self._iters = []
        self._run_start = time.time()
        self._calls_max = calls_max
        self._log(f"\n{'='*60}")
        self._log(f"QUESTION: {question}")
        self._log(f"Budget: {calls_max}")
        self._log(f"{'='*60}")

    def log_step(self, tag: str, repr_str: str, p: float, sigma: float):
        """Called for each candidate proposed by policy."""
        record = StepRecord(tag=tag, repr=repr_str[:120], p=p, sigma=sigma)
        self._steps.append(record)
        self._log(f"  [{tag}] {repr_str[:70]} | p={p:.3f} sigma={sigma:.3f}")

    def log_iter(self, calls_used: int, calls_max: int, terminal: bool,
                 leaf: bool, value: float, wm: list[str]):
        """Called after each _run_search iteration."""
        record = IterRecord(
            calls_used=calls_used,
            calls_max=calls_max,
            terminal=terminal,
            leaf=leaf,
            value=value,
            wm_len=len(wm),
            wm_snapshot=list(wm),
        )
        self._iters.append(record)
        self._log(
            f"  iter: calls={calls_used}/{calls_max} "
            f"terminal={terminal} leaf={leaf} "
            f"value={value:.3f} wm_len={len(wm)}"
        )

    def finish_run(self, result, kernel=None):
        """Called after inference completes. Pass MCTSResult or InferenceResult."""
        elapsed = time.time() - self._run_start

        # Handle both InferenceResult and MCTSResult
        if hasattr(result, 'joint_p'):
            joint_p   = result.joint_p
            max_sigma = result.max_sigma
            calls     = result.llm_calls_used
            artifact  = getattr(result, 'artifact_id', None)
            answer    = getattr(result, 'answer', '')
        else:
            joint_p   = result.best_joint_p
            max_sigma = result.best_max_sigma
            calls     = result.llm_calls_used
            artifact  = None
            answer    = ''

        wm_final = list(kernel.wm) if kernel is not None else []

        run = RunRecord(
            question=self._question,
            success=result.success,
            joint_p=joint_p,
            max_sigma=max_sigma,
            calls_used=calls,
            calls_max=self._calls_max,
            artifact_id=artifact,
            answer=answer,
            wm_final=wm_final,
            steps=list(self._steps),
            iters=list(self._iters),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            elapsed_s=round(elapsed, 2),
        )

        # Auto-score dimensions
        run.scores = self._auto_score(run)

        self._runs.append(run)
        self._save_jsonl(run)
        self._print_run_summary(run)

        return run

    # -----------------------------------------------------------------------
    # Auto-scoring
    # -----------------------------------------------------------------------

    def _auto_score(self, run: RunRecord) -> dict:
        """
        Auto-score the 8 human RL dimensions from trace data.
        Returns dict of dimension -> bool.
        """
        wm = run.wm_final
        steps = run.steps

        has_create   = any(s.tag == "CREATE" for s in steps)
        has_goal     = any(s.tag in ("GOAL", "GOAL_NEGATED") for s in steps)
        has_generate = any(s.tag == "GENERATE" for s in steps)
        has_primitive = any(s.tag == "PRIMITIVE" for s in steps)

        # CREATE_used: CREATE must exist AND appear before the first GOAL
        first_create_idx = next((i for i, s in enumerate(steps) if s.tag == "CREATE"), None)
        first_goal_idx   = next((i for i, s in enumerate(steps) if s.tag in ("GOAL", "GOAL_NEGATED")), None)
        has_create = (first_create_idx is not None and
                      (first_goal_idx is None or first_create_idx < first_goal_idx))

        # GIVEN discipline: no GIVEN whose repr appears to be a claim
        # (heuristic: if the question words appear in the GIVEN, it's likely a claim)
        given_steps = [s for s in steps if s.tag == "GIVEN"]
        given_abuse = any(
            any(word in s.repr.lower() for word in ["impairs", "causes", "safe", "round", "boils"])
            for s in given_steps
            if not any(q_word in s.repr.lower() for q_word in run.question.lower().split()[:3])
        )

        # Goal references artifact: GOAL subject or object is a created id
        created_ids = {s.repr.replace("CREATE(", "").replace(")", "").strip()
                       for s in steps if s.tag == "CREATE"}
        goal_steps = [s for s in steps if s.tag in ("GOAL", "GOAL_NEGATED")]
        goal_refs_artifact = any(
            any(cid in s.repr for cid in created_ids)
            for s in goal_steps
        ) if created_ids else False

        # Valid chain: goal was satisfied
        valid_chain = run.success

        # Answer quality: non-empty, no formal language leaked
        answer_quality = (
            len(run.answer) > 20 and
            "FACT(" not in run.answer and
            "RULE(" not in run.answer and
            run.answer != "No answer found."
        )

        return {
            "CREATE_used":        has_create,
            "GOAL_refs_artifact": goal_refs_artifact,
            "GIVEN_discipline":   not given_abuse,
            "PRIMITIVE_used":     has_primitive,
            "GENERATE_called":    has_generate,
            "valid_chain":        valid_chain,
            "answer_quality":     answer_quality,
        }

    # -----------------------------------------------------------------------
    # Summaries
    # -----------------------------------------------------------------------

    def _print_run_summary(self, run: RunRecord):
        status = "✓ SUCCESS" if run.success else "✗ FAILURE"
        self._log(f"\n--- Run Summary ---")
        self._log(f"  {status} | P={run.joint_p:.3f} σ={run.max_sigma:.3f} | calls={run.calls_used}/{run.calls_max} | {run.elapsed_s:.1f}s")
        self._log(f"  Answer: {run.answer[:120]!r}")
        scores_str = ' '.join(f'{k}={"PASS" if v else "FAIL"}' for k, v in run.scores.items())
        self._log(f"  Scores: {scores_str}")

    def print_batch_summary(self):
        if not self._runs:
            return

        n = len(self._runs)
        n_success = sum(1 for r in self._runs if r.success)
        avg_p = sum(r.joint_p for r in self._runs) / n
        avg_calls = sum(r.calls_used for r in self._runs) / n

        # Dimension pass rates
        dims = list(self._runs[0].scores.keys())
        dim_rates = {
            d: sum(1 for r in self._runs if r.scores.get(d, False)) / n
            for d in dims
        }

        summary = f"""
{'='*60}
BATCH SUMMARY ({n} runs)
{'='*60}
  Success rate:  {n_success}/{n} ({100*n_success/n:.0f}%)
  Avg joint_p:   {avg_p:.3f}
  Avg calls:     {avg_calls:.1f}

DIMENSION PASS RATES:
"""
        for dim, rate in sorted(dim_rates.items(), key=lambda x: x[1]):
            bar = "#" * int(rate * 20) + "." * (20 - int(rate * 20))
            flag = " ← FIX THIS" if rate < 0.7 else ""
            summary += f"  {dim:<22} {bar} {100*rate:.0f}%{flag}\n"

        summary += f"\nTraces saved: {self.jsonl_path}\n"
        summary += "=" * 60

        print(summary)
        self._log(summary)

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------

    def _save_jsonl(self, run: RunRecord):
        """Save run as JSONL entry. Steps converted to dicts."""
        entry = {
            "question":    run.question,
            "success":     run.success,
            "joint_p":     run.joint_p,
            "max_sigma":   run.max_sigma,
            "calls_used":  run.calls_used,
            "calls_max":   run.calls_max,
            "artifact_id": run.artifact_id,
            "answer":      run.answer,
            "wm_final":    run.wm_final,
            "steps":       [asdict(s) for s in run.steps],
            "scores":      run.scores,
            "timestamp":   run.timestamp,
            "elapsed_s":   run.elapsed_s,
        }
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _log(self, msg: str):
        print(msg)
        self._txt_file.write(msg + "\n")

    def close(self):
        self._txt_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()