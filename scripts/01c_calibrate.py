import argparse
import os
import sys

# Add project root to sys.path
sys.path.append(os.getcwd())

from src.oracle.calibrator import EnergyCalibrator


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate per-action, per-dataset energy costs (Joules) with CodeCarbon."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["hotpot", "squad", "nq", "triviaqa", "popqa", "twowiki", "musique"],
        default=["hotpot", "squad", "nq"],
        help="Datasets to calibrate (default: hotpot squad nq).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Measured iterations per action per dataset (default: 10).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Untimed warm-up passes per dataset before CodeCarbon capture (default: 2).",
    )
    parser.add_argument(
        "--index-type",
        default="hnsw",
        choices=["hnsw", "ivf", "flat"],
        help="Dense FAISS index topology (default: hnsw).",
    )
    parser.add_argument(
        "--output",
        default="data/meta/cost_table.json",
        help="Output JSON path (default: data/meta/cost_table.json).",
    )
    parser.add_argument(
        "--ephemeral",
        action="store_true",
        help="Use tiny in-memory EphemeralRetriever (smoke testing only; not for HPC calibration).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling calibration queries (default: 42).",
    )
    parser.add_argument(
        "--director-model",
        default=None,
        help="Optional HF model ID for Director calibration (defaults to DIRECTOR_MODEL env / Qwen2.5-3B-Instruct).",
    )
    parser.add_argument(
        "--sft-adapter",
        default=None,
        help="Optional SFT LoRA adapter directory to attach during Director router calibration.",
    )
    parser.add_argument(
        "--router-only",
        action="store_true",
        help="Calibrate only router_decision and copy worker costs from --base-cost-table.",
    )
    parser.add_argument(
        "--base-cost-table",
        default="data/meta/cost_table.json",
        help="Source cost table for worker costs when --router-only is enabled.",
    )
    args = parser.parse_args()

    calibrator = EnergyCalibrator(
        datasets=args.datasets,
        iterations=args.iterations,
        warmup=args.warmup,
        index_type=args.index_type,
        output_path=args.output,
        use_ephemeral=args.ephemeral,
        seed=args.seed,
        director_model=args.director_model,
        sft_adapter=args.sft_adapter,
        router_only=args.router_only,
        base_cost_table=args.base_cost_table,
    )
    calibrator.run()


if __name__ == "__main__":
    main()
