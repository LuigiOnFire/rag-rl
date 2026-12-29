import sys
import os
import json
import time
import logging
import random
import argparse
from collections import Counter

# Add project root to sys.path
sys.path.append(os.getcwd())

from src.agent import workers
from src.env import cost_table as cost_table_mod
from src.env.engine import corpus_type_for_dataset
from src.env.state import GreenState, create_initial_state
from src.env.retriever import EphemeralRetriever, GlobalRetriever
from src.oracle.search import OracleSearch, WaterfallOracle
from src.data.loader import MixedStreamer

# Frequency with which to force decomposition
FORCE_DECOMP_RATE = 1


def main():
    parser = argparse.ArgumentParser(description="Generate golden Oracle trajectories for SFT.")
    parser.add_argument("--datasets", type=str, default="hotpot", help="Comma-separated dataset names (e.g. 'hotpot,squad,nq').")
    parser.add_argument("--limit", type=int, default=500, help="Number of samples per dataset to process.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling.")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional output run directory.")
    parser.add_argument(
        "--real-corpus",
        action="store_true",
        help="Use full-corpus GlobalRetriever (fullwiki/dpr_wiki) on train split with offline calibrated costs.",
    )
    parser.add_argument("--index-type", type=str, default="hnsw", choices=["hnsw", "flat"], help="Dense index type for --real-corpus.")
    parser.add_argument("--cost-table-path", type=str, default=None, help="Optional calibrated cost_table JSON path for strategy cost sorting.")
    args = parser.parse_args()

    # Initialize Logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )
    logging.getLogger("fsspec").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    print("Starting Oracle Generation...")

    if args.cost_table_path:
        os.environ["COST_TABLE_PATH"] = args.cost_table_path
        cost_table_mod.COST_TABLE_PATH = args.cost_table_path
        cost_table_mod.reload_cost_table(args.cost_table_path)
        print(f"Using calibrated cost table: {args.cost_table_path}")

    # Create Run Directory
    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir or f"data/trajectories/run_{run_id}"
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run Directory: {run_dir}")

    gold_path = f"{run_dir}/gold_trajectories.jsonl"

    active_datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    dataset_configs = {}
    for ds in active_datasets:
        if args.real_corpus:
            dataset_configs[ds] = {"setting": "fullwiki", "split": "train"} if ds == "hotpot" else {"split": "train"}
        else:
            dataset_configs[ds] = {"setting": "distractor", "split": "train"} if ds == "hotpot" else {"split": "train"}

    streamer = MixedStreamer(
        dataset_names=active_datasets,
        limit=args.limit,
        shuffle=True,
        seed=args.seed,
        configs=dataset_configs,
    )

    print(
        f"Streaming {streamer.n_limit} of {streamer.total_available:,} available examples "
        f"from: {', '.join(active_datasets)} (real_corpus={args.real_corpus}, index={args.index_type})"
    )

    # Pre-initialize per-corpus WaterfallOracles when using real full-corpus indices
    oracles_by_corpus = {}
    if args.real_corpus:
        for ds in active_datasets:
            ctype = corpus_type_for_dataset(ds)
            if ctype not in oracles_by_corpus:
                print(f"Loading GlobalRetriever(corpus={ctype}, index={args.index_type})...")
                retriever = GlobalRetriever.get_instance(corpus_type=ctype, index_type=args.index_type)
                oracles_by_corpus[ctype] = WaterfallOracle(retriever=retriever, offline_energy=True)

    total = streamer.n_limit
    count = 0
    solved_count = 0
    strategy_counts = Counter()

    for sample in streamer.stream():
        question = sample["question"]
        ds_name = sample.get("dataset", active_datasets[0])
        ground_truth = sample.get("answers") or (sample["ground_truth"] if "ground_truth" in sample else sample["answer"])

        log_file = f"{run_dir}/q_{count}.log"
        workers.configure_worker_logging(log_file)

        print(f"\n[{count+1}/{total}] [{ds_name}] Processing: {question}")

        if args.real_corpus:
            ctype = corpus_type_for_dataset(ds_name)
            oracle_search = oracles_by_corpus[ctype]
        else:
            corpus = sample.get("corpus")
            if not corpus:
                print("  -> Warning: No corpus found for Ephemeral Retriever. Pass --real-corpus for fullwiki/dpr_wiki.")
                count += 1
                continue
            retriever = EphemeralRetriever(documents=corpus)
            oracle_search = WaterfallOracle(retriever=retriever)

        start_state = create_initial_state(question, dataset=ds_name)
        solution_state, debug_info = oracle_search.solve(start_state, ground_truth)

        if solution_state:
            solved_count += 1
            strat_key = str(debug_info.get("strategy"))
            strategy_counts[strat_key] += 1
            print(f"  -> Solution found! Strategy: {strat_key} | Cost: {solution_state['total_joules']:.1f} J")

            steps_out = debug_info.get("sft_trajectory", [])
            record = {
                "dataset": ds_name,
                "question": question,
                "ground_truth": ground_truth,
                "strategy": strat_key,
                "total_joules": float(solution_state.get("total_joules", 0.0)),
                "steps": steps_out,
                "judge_log": solution_state.get("judge_log", "Unknown"),
            }
            with open(gold_path, "a", encoding="utf-8") as f_gold:
                f_gold.write(json.dumps(record) + "\n")
        else:
            strategy_counts["UNSOLVED"] += 1
            print("  -> No solution found.")

        count += 1

    print(f"\nGeneration complete ({solved_count}/{count} solved). Saved results to {gold_path}")
    print("Strategy distribution:")
    for k, v in strategy_counts.most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
