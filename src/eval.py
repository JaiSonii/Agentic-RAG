from __future__ import annotations

import json
import os

from src.agent.main import Agent

TEST_QUERIES = [
    # Test 1 — Verification Challenge
    "What is the total number of jobs reported, and where exactly is this stated?",
    # Test 2 — Data Synthesis Challenge
    "Compare the concentration of 'Pure-Play' cybersecurity firms in the South-West against the National Average.",
    # Test 3 — Forecasting Challenge
    "Based on our 2022 baseline and the stated 2030 job target, what is the required compound annual growth rate (CAGR) to hit that goal?",
]


def main() -> None:
    agent = Agent(
        llm_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        temperature=0.0,
        max_iterations=12,
    )

    all_traces = []
    os.makedirs("./logs", exist_ok=True)

    for i, query in enumerate(TEST_QUERIES, start=1):
        print(f"\n{'#'*70}")
        print(f"# Test {i}")
        print(f"{'#'*70}")
        trace = agent.query(query)
        path = agent.save_trace(trace, output_dir="./logs")
        all_traces.append({"test": i, "trace_file": path, "answer": trace["answer"]})

    # Write a summary file
    summary_path = "./logs/eval_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_traces, f, indent=2)

    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print(f"{'='*60}")
    for item in all_traces:
        print(f"\nTest {item['test']}:")
        print(f"  Answer: {item['answer'][:200]}…" if len(item["answer"]) > 200 else f"  Answer: {item['answer']}")
        print(f"  Trace : {item['trace_file']}")
    print(f"\nFull summary: {summary_path}")


if __name__ == "__main__":
    main()