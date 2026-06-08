#!/usr/bin/env python3

import os
import re
import sys
import json
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from questions import QUESTIONS

if len(sys.argv) != 5:
    print("Usage:")
    print("  python run_batch.py <iterations> <model> <cot_level> <max_llm_calls>")
    sys.exit(1)

iterations = int(sys.argv[1])
model = sys.argv[2]
cot_level = sys.argv[3]
max_llm_calls = int(sys.argv[4])

if "OPENAI_API_KEY" not in os.environ:
    print("ERROR: OPENAI_API_KEY not set")
    sys.exit(1)

Path("logs").mkdir(exist_ok=True)

existing = []
for p in Path("logs").glob("batch_iter_*.jsonl"):
    m = re.search(r"batch_iter_(\d+)", p.name)
    if m:
        existing.append(int(m.group(1)))

batch_id = max(existing, default=0) + 1
combined_log = Path("logs") / f"batch_iter_{batch_id}.jsonl"
console_log = Path("logs") / f"console_batch_{batch_id}.txt"

jobs = []
for iteration in range(1, iterations + 1):
    for q_idx, question in enumerate(QUESTIONS):
        run_name = f"batch_{batch_id}_iter_{iteration}_q{q_idx}"
        jobs.append((iteration, q_idx, run_name, question))

workers = min(20, len(jobs))

print(f"Batch: {batch_id}")
print(f"Questions: {len(QUESTIONS)}")
print(f"Iterations: {iterations}")
print(f"Total jobs: {len(jobs)}")
print(f"Workers: {workers}")
print(f"Combined log: {combined_log}")

def run_one(job):
    iteration, q_idx, run_name, question = job

    cmd = [
        sys.executable,
        "-u",
        "run_rl.py",
        "--question",
        question,
        "--run-name",
        run_name,
        "--model",
        model,
        "--cot-level",
        cot_level,
        "--max-llm-calls",
        str(max_llm_calls),
    ]

    proc = subprocess.run(
        cmd,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
    )

    with open(console_log, "a", encoding="utf-8") as f:
        f.write(f"\n=== {run_name} ===\n")
        f.write(proc.stdout or "")
        f.write(proc.stderr or "")

    if proc.returncode != 0:
        return {
            "iteration": iteration,
            "question_index": q_idx,
            "run_name": run_name,
            "question": question,
            "success": False,
            "error": f"subprocess failed with code {proc.returncode}",
            "console_log": str(console_log),
        }

    trace_path = Path("logs") / f"traces_{run_name}.jsonl"
    if trace_path.exists():
        lines = [ln for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        data = json.loads(lines[-1]) if lines else {}
    else:
        data = {}

    data["iteration"] = iteration
    data["question_index"] = q_idx
    data["run_name"] = run_name
    data["question"] = question

    # Delete per-job trace/debug files after merging into final batch log.
    for tmp in [
        Path("logs") / f"traces_{run_name}.jsonl",
        Path("logs") / f"debug_{run_name}.txt",
    ]:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass

    return data


results = []

with ThreadPoolExecutor(max_workers=workers) as executor:
    futures = [executor.submit(run_one, job) for job in jobs]

    for future in as_completed(futures):
        result = future.result()
        results.append(result)

        status = "PASS" if result.get("success") else "FAIL"
        print(f"{status} {result.get('run_name')} q{result.get('question_index')}")

results.sort(key=lambda x: (x.get("iteration", 0), x.get("question_index", 0)))

with open(combined_log, "w", encoding="utf-8") as out:
    for r in results:
        out.write(json.dumps(r, ensure_ascii=False) + "\n")

passed = sum(1 for r in results if r.get("success"))
total = len(results)

print()
print(f"Done: {passed}/{total} passed")
print(f"Wrote: {combined_log}")
