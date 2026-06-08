#!/usr/bin/env python3

"""
Run exactly one PNSR question and write traces through TraceLogger.

Usage:
  python run_rl.py \
    --question "Is the earth round?" \
    --run-name batch_1_iter_1_q0 \
    --model gpt-4o-mini \
    --cot-level medium \
    --max-llm-calls 20
"""

import sys
import os
import argparse
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from policy.model import PolicyModel
from policy.generator import GeneratorModel
from probability.model import ProbabilityModel, APIValueModel
from inference import InferenceEngine
from trace_logger import TraceLogger

K = 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cot-level", required=True)
    parser.add_argument("--max-llm-calls", type=int, required=True)
    args = parser.parse_args()

    policy = PolicyModel(model=args.model, cot_level=args.cot_level)
    value = APIValueModel()
    prob = ProbabilityModel(model=args.model, cot_level=args.cot_level)
    generator = GeneratorModel(model=args.model, cot_level=args.cot_level)

    engine = InferenceEngine(
        policy=policy,
        value=value,
        probability=prob,
        generator=generator,
        max_llm_calls=args.max_llm_calls,
        k=K,
    )

    os.makedirs("logs", exist_ok=True)

    with TraceLogger(log_dir="logs", run_name=args.run_name) as logger:
        result = engine.run(args.question, trace_logger=logger)
        logger.print_batch_summary()

    payload = {
        "run_name": args.run_name,
        "question": result.question,
        "success": result.success,
        "joint_p": result.joint_p,
        "max_sigma": result.max_sigma,
        "llm_calls_used": result.llm_calls_used,
        "artifact_id": result.artifact_id,
        "answer": result.answer,
    }

    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
