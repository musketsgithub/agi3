#!/usr/bin/env python3

import os
import re
import sys
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

if len(sys.argv) != 2:
    print("Usage:")
    print("  python run_batch.py <count>")
    sys.exit(1)

count = int(sys.argv[1])

existing = []

for pth in Path("logs").glob("traces_iter_*.jsonl"):
    try:
        existing.append(
            int(pth.stem.split("_")[-1])
        )
    except Exception:
        pass

start_iter = max(existing, default=0) + 1

if "OPENAI_API_KEY" not in os.environ:
    print("ERROR: OPENAI_API_KEY not set")
    sys.exit(1)

WORKERS = count

base_run = Path("run_rl.py")

if not base_run.exists():
    print("ERROR: run_rl.py not found")
    sys.exit(1)


def run_one(iter_num: int):
    run_name = f"iter_{iter_num}"
    temp_file = Path(f"_run_rl_{run_name}.py")

    text = base_run.read_text(encoding="utf-8")

    text = re.sub(
        r'RUN_NAME\s*=\s*"[^"]+"',
        f'RUN_NAME      = "{run_name}"',
        text,
        count=1,
    )

    temp_file.write_text(text, encoding="utf-8")

    print(f"\n{'=' * 80}")
    print(f"STARTING {run_name}")
    print(f"{'=' * 80}")

    try:
        Path("logs").mkdir(exist_ok=True)
        log_file = Path("logs") / f"console_{run_name}.txt"

        with open(log_file, "w", encoding="utf-8") as f:
            result = subprocess.run(
                [sys.executable, "-u", str(temp_file)],
                env=os.environ.copy(),
                stdout=f,
                stderr=subprocess.STDOUT,
            )

        if result.returncode != 0:
            raise RuntimeError(
                f"{run_name} failed with exit code {result.returncode}. See {log_file}"
            )

        print(f"\n✓ COMPLETED {run_name}")

    finally:
        try:
            temp_file.unlink()
        except FileNotFoundError:
            pass

    return run_name


iters = list(range(start_iter, start_iter + count))

print(f"\nLaunching {count} runs with {WORKERS} workers...")
print(f"Iterations: iter_{start_iter} → iter_{start_iter + count - 1}")

with ThreadPoolExecutor(max_workers=WORKERS) as executor:
    futures = [executor.submit(run_one, i) for i in iters]

    for future in as_completed(futures):
        try:
            future.result()
        except Exception as e:
            print(f"\nERROR: {e}")
            sys.exit(1)

print("\nALL RUNS COMPLETE")