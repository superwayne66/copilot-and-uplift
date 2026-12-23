"""Unified CLI entry point for CausalGrowth (Project 1) & DataMind Copilot (Project 2)."""
from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CausalGrowth (Uplift MILP) & DataMind (RAG + LangGraph Copilot) CLI"
    )
    parser.add_argument(
        "target",
        choices=["project1", "project2", "dashboard", "test"],
        help="Component to run: project1 | project2 | dashboard | test",
    )
    args = parser.parse_args()

    if args.target == "project1":
        from project1_uplift_subsidy.run_pipeline import main as run_p1

        run_p1()
    elif args.target == "project2":
        from project2_analytics_copilot.eval.run_eval import main as run_p2

        run_p2()
    elif args.target == "dashboard":
        subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard/app.py"], check=True)
    elif args.target == "test":
        subprocess.run([sys.executable, "-m", "pytest", "-v"], check=True)


if __name__ == "__main__":
    main()
