#!/usr/bin/env python3
"""
Entry point for the Schema Field Mapper pipeline.

Usage:
    python run_pipeline.py --mode offline               # no API key needed
    ANTHROPIC_API_KEY=sk-... python run_pipeline.py --mode live
    python run_pipeline.py --mode live --model claude-opus-4-1

Output is written to output/mapping_result.json.
"""
import argparse
import json
import os
import sys

from pipeline.pipeline import run_pipeline
from pipeline.llm_client import AnthropicLLMClient, HeuristicLLMClient


def main():
    parser = argparse.ArgumentParser(description="Map legacy_hrm (MySQL) fields to people_platform (MongoDB)")
    parser.add_argument("--mode", choices=["live", "offline"], default="offline",
                         help="live = real Claude API calls (needs ANTHROPIC_API_KEY); "
                              "offline = deterministic rule-based fallback, no network needed")
    parser.add_argument("--model", default="claude-sonnet-4-5")
    parser.add_argument("--out", default="output/mapping_result.json")
    args = parser.parse_args()

    if args.mode == "live":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("ERROR: --mode live requires ANTHROPIC_API_KEY to be set.", file=sys.stderr)
            sys.exit(1)
        llm = AnthropicLLMClient(model=args.model)
    else:
        llm = HeuristicLLMClient()

    result = run_pipeline(llm)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    n_fields = sum(len(t["field_mappings"]) for t in result["tables"])
    print(f"Wrote {args.out} — {len(result['tables'])} table(s), {n_fields} field mapping(s). mode={args.mode}")


if __name__ == "__main__":
    main()
