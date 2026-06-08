"""
Run all PNSR integration tests and print a colored summary.

Usage:
  python integration_tests/run_all.py

Skips API tests if OPENAI_API_KEY is not set.
"""
import sys
import os
import time
import importlib

# Ensure integration_tests/ is on the path so imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Ensure pnsr root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

TESTS = [
    ("test_rl",             "RL trainer",           False),    
    ("test_mcts",          "MCTS (local models)",  False),
    ("test_mcts_api",      "MCTS (API models)",    True),
    ("test_sft",           "SFT trainers",         False),
    # ("test_inference_api", "Inference API",        True),
]


def main():
    use_api = "OPENAI_API_KEY" in os.environ
    results = []

    print(f"\n{BOLD}{'='*55}{RESET}")
    print(f"{BOLD}  PNSR Integration Tests{RESET}")
    print(f"{BOLD}{'='*55}{RESET}")
    print(f"  API key: {'✓ set' if use_api else '✗ not set (API tests will be skipped)'}\n")

    for module_name, label, requires_api in TESTS:
        if requires_api and not use_api:
            print(f"  {YELLOW}SKIP{RESET}  {label}")
            results.append((label, "skip", 0.0, None))
            continue

        print(f"  {BOLD}RUN{RESET}   {label}")
        try:
            mod = importlib.import_module(module_name)
            start = time.time()
            success = mod.run(verbose=True)
            elapsed = time.time() - start

            if success:
                print(f"  {GREEN}PASS{RESET}  {label} ({elapsed:.1f}s)")
                results.append((label, "pass", elapsed, None))
            else:
                print(f"  {RED}FAIL{RESET}  {label} ({elapsed:.1f}s)")
                results.append((label, "fail", elapsed, "run() returned False"))
        except Exception as e:
            elapsed = time.time() - start if 'start' in dir() else 0.0
            print(f"  {RED}FAIL{RESET}  {label} — {e}")
            results.append((label, "fail", 0.0, str(e)))

    # Summary
    passed  = [r for r in results if r[1] == "pass"]
    failed  = [r for r in results if r[1] == "fail"]
    skipped = [r for r in results if r[1] == "skip"]

    print(f"\n{BOLD}{'='*55}{RESET}")
    print(f"{BOLD}  Summary{RESET}")
    print(f"{BOLD}{'='*55}{RESET}")

    for label, status, elapsed, err in results:
        if status == "pass":
            print(f"  {GREEN}✓  PASS{RESET}  {label} ({elapsed:.1f}s)")
        elif status == "fail":
            msg = f" — {err}" if err else ""
            print(f"  {RED}✗  FAIL{RESET}  {label}{msg}")
        else:
            print(f"  {YELLOW}~  SKIP{RESET}  {label}")

    print()
    total = len(passed) + len(failed) + len(skipped)
    if failed:
        print(f"{RED}{BOLD}  {len(passed)} passed  {len(failed)} failed  {len(skipped)} skipped  ({total} total){RESET}\n")
        sys.exit(1)
    else:
        print(f"{GREEN}{BOLD}  {len(passed)} passed  {len(skipped)} skipped  ({total} total){RESET}\n")
        sys.exit(0)


if __name__ == "__main__":
    main()