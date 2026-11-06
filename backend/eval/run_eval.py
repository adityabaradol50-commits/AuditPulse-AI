"""CLI Runner for AuditPulse AI Ragas Evaluation Pipeline.

Standalone entry point to trigger evaluation runs and display formatted
benchmark metric results. Designed for local development and CI/CD gates.

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --threshold 0.85
"""

from __future__ import annotations

import argparse
import sys

from eval.eval_pipeline import run_evaluation


def main(argv: list[str] | None = None) -> int:
    """Run evaluation pipeline and print results.

    Parameters
    ----------
    argv : list[str] | None
        CLI arguments (defaults to ``sys.argv[1:]`` when *None*).

    Returns
    -------
    int
        Exit code: 0 if all metrics pass, 1 otherwise.
    """
    parser = argparse.ArgumentParser(
        description="AuditPulse AI — Ragas Evaluation Pipeline Runner",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.80,
        help="Minimum passing score for each metric (default: 0.80).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Force deterministic mock scoring (no LLM API calls).",
    )
    args = parser.parse_args(argv)

    print("=" * 62)
    print("  AuditPulse AI — Ragas Evaluation Pipeline")
    print("=" * 62)
    print(f"  Threshold : {args.threshold:.2f}")
    print(f"  Mode      : {'Mock (deterministic)' if args.mock else 'Auto (LLM if key present)'}")
    print("-" * 62)
    print()

    use_mock = True if args.mock else None
    result = run_evaluation(threshold=args.threshold, use_mock=use_mock)

    print(result.summary_table())
    print()

    if result.passed:
        print("✅ All evaluation benchmarks PASSED.")
    else:
        print("❌ Evaluation FAILED — one or more metrics below threshold.")
        # Print per-metric breakdown for failures
        for metric, status in result.per_metric_status.items():
            if not status:
                score = result.metrics.get(metric, 0.0)
                print(f"   ✗ {metric}: {score:.4f} < {args.threshold:.2f}")

    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())

