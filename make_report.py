from __future__ import annotations
import argparse
from pathlib import Path
from src.lr5.reporting import build_combined_report


def main():
    p = argparse.ArgumentParser(description="Build LR5 tables/plots from results.jsonl")
    p.add_argument("--stability-dir", default=None)
    p.add_argument("--faults-dir", default=None)
    p.add_argument("--transfer-dir", default=None)
    p.add_argument("--output-dir", default="reports/generated/combined")
    a = p.parse_args()
    report = build_combined_report(a.stability_dir, a.faults_dir, a.transfer_dir, a.output_dir)
    print("episodes:", report["n_episodes"])
    print("report:", a.output_dir)
    print("manual review:", report["manual_review"])

if __name__ == "__main__":
    main()
