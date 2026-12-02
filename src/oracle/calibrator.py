import json
import logging
import os
import statistics
import time
from typing import Dict, List, Optional, Sequence

from codecarbon import EmissionsTracker

from src.agent import actions, workers
from src.data.loader import MixedStreamer
from src.env.cost_table import normalize_dataset_key, reload_cost_table
from src.env.engine import GreenEngine, corpus_type_for_dataset
from src.env.retriever import EphemeralRetriever, GlobalRetriever
from src.env.state import GreenState, create_initial_state

logger = logging.getLogger(__name__)

# Actions that naturally run with retrieved evidence in context
_CONTEXT_ACTIONS = {
    actions.ACTION_GEN_SLM,
    actions.ACTION_GEN_LLM,
    actions.ACTION_RSN_SLM,
    actions.ACTION_RSN_LLM,
}


class EnergyCalibrator:
    """
    Profiles per-action, per-dataset hardware energy (Joules), latency (s), and
    effective power (W) via CodeCarbon over the active Qwen2.5 + Lucene/FAISS HNSW stack.
    Saves structured results to data/meta/cost_table.json consumed by src/env/cost_table.py.
    """

    def __init__(
        self,
        datasets: Sequence[str] = ("hotpot", "squad", "nq"),
        iterations: int = 10,
        warmup: int = 2,
        index_type: str = "hnsw",
        output_path: str = "data/meta/cost_table.json",
        use_ephemeral: bool = False,
        seed: int = 42,
    ):
        self.datasets = [normalize_dataset_key(ds) for ds in datasets]
        self.iterations = max(1, int(iterations))
        self.warmup = max(0, int(warmup))
        self.index_type = index_type
        self.output_path = output_path
        self.use_ephemeral = use_ephemeral
        self.seed = seed

        self.dataset_costs: Dict[str, Dict[str, float]] = {}
        self.default_costs: Dict[str, float] = {}
        self.telemetry: Dict[str, Dict[str, Dict[str, object]]] = {}

        # Fallback dummy data used only when use_ephemeral=True
        self.dummy_docs = [
            "France: The capital of France is Paris, located along the Seine River.",
            "Photosynthesis: Photosynthesis converts light energy into chemical energy in plants.",
            "Python: Python is a high-level, general-purpose programming language created by Guido van Rossum.",
        ]
        self.dummy_queries = [
            "What is the capital of France?",
            "Who created the Python programming language?",
            "What process do plants use to convert light energy into chemical energy?",
        ]

    def _load_queries(self, dataset: str, count: int) -> List[str]:
        if self.use_ephemeral:
            return [self.dummy_queries[i % len(self.dummy_queries)] for i in range(count)]

        ds_cfg = (
            {"setting": "fullwiki", "split": "validation"}
            if dataset == "hotpot"
            else {"split": "validation"}
        )
        streamer = MixedStreamer(
            dataset_names=[dataset],
            weights=[1.0],
            shuffle=True,
            seed=self.seed,
            configs={dataset: ds_cfg},
        )
        queries: List[str] = []
        for sample in streamer.stream():
            queries.append(sample["question"])
            if len(queries) >= count:
                break
        if not queries:
            raise RuntimeError(f"Could not load calibration queries for dataset '{dataset}'.")
        while len(queries) < count:
            queries.append(queries[len(queries) % len(queries)])
        return queries

    def _build_retriever(self, dataset: str):
        if self.use_ephemeral:
            return EphemeralRetriever(documents=self.dummy_docs)
        corpus_type = corpus_type_for_dataset(dataset)
        return GlobalRetriever.get_instance(corpus_type=corpus_type, index_type=self.index_type)

    def _start_tracker(self) -> EmissionsTracker:
        """Start CodeCarbon while hiding SLURM_* env vars to avoid Slurm scontrol/parser crashes."""
        hidden_slurm_vars = {}
        for key in list(os.environ.keys()):
            if key.startswith("SLURM"):
                hidden_slurm_vars[key] = os.environ.pop(key)
        try:
            tracker = EmissionsTracker(
                measure_power_secs=0.25,
                save_to_file=False,
                log_level="error",
            )
            tracker.start()
            return tracker
        finally:
            os.environ.update(hidden_slurm_vars)

    @staticmethod
    def _extract_joules(task) -> float:
        if task and hasattr(task, "emissions_data"):
            energy_kwh = task.emissions_data.energy_consumed
        elif task and hasattr(task, "energy_consumed"):
            energy_kwh = task.energy_consumed
        else:
            energy_kwh = 0.0
        return float(energy_kwh) * 3_600_000.0

    def _warmup_stack(self, engine: GreenEngine, dataset: str, queries: List[str]) -> None:
        if self.warmup <= 0:
            return
        print(f"  Running {self.warmup} warm-up pass(es) (Lucene + {self.index_type.upper()} + SLM + LLM)...")
        for i in range(self.warmup):
            q = queries[i % len(queries)]
            state = create_initial_state(q, dataset=dataset)
            for aid in (
                actions.ACTION_RET_KEY,
                actions.ACTION_RET_VEC,
                actions.ACTION_GEN_SLM,
                actions.ACTION_GEN_LLM,
            ):
                try:
                    state = engine.step(state, aid)
                except Exception as exc:
                    logger.warning("Warm-up step %s failed: %s", actions.get_action_name(aid), exc)
                if state.get("status") in ("SOLVED", "FAILED"):
                    state = create_initial_state(q, dataset=dataset)

    def _prepare_state_for_action(
        self,
        engine: GreenEngine,
        dataset: str,
        query: str,
        action_id: int,
    ) -> GreenState:
        state = create_initial_state(query, dataset=dataset)
        if action_id in _CONTEXT_ACTIONS:
            # Seed state with realistic retrieved documents outside the timed/tracked window
            try:
                state = engine.step(state, actions.ACTION_RET_KEY)
            except Exception as exc:
                logger.warning("Context prep RET_KEY failed for %s: %s", dataset, exc)
        return state

    def run(self) -> Dict[str, object]:
        print("Initializing CodeCarbon calibration...")
        print(
            f"Datasets: {', '.join(self.datasets)} | Index: {self.index_type} | "
            f"Warmup: {self.warmup} | Iterations/action: {self.iterations} | "
            f"SLM: {workers.SLM_NAME} | LLM: {workers.LLM_NAME}"
        )

        tracker = self._start_tracker()
        current_corpus: Optional[str] = None

        try:
            for ds in self.datasets:
                corpus_type = "ephemeral" if self.use_ephemeral else corpus_type_for_dataset(ds)
                if not self.use_ephemeral and current_corpus is not None and corpus_type != current_corpus:
                    # Free previous FAISS index + corpus pickle before loading the next corpus
                    GlobalRetriever._instances.clear()
                current_corpus = corpus_type

                print(f"\n=== Calibrating dataset: {ds} (corpus={corpus_type}, index={self.index_type}) ===")
                retriever = self._build_retriever(ds)
                engine = GreenEngine(retriever=retriever, offline_energy=True)

                total_needed = max(self.warmup, self.iterations)
                queries = self._load_queries(ds, total_needed)
                self._warmup_stack(engine, ds, queries)

                ds_costs: Dict[str, float] = {}
                ds_telemetry: Dict[str, Dict[str, object]] = {}

                for action_id in actions.ALL_ACTION_IDS:
                    name = actions.get_action_name(action_id)
                    if action_id == actions.ACTION_FAIL:
                        ds_costs[str(action_id)] = 0.0
                        ds_telemetry[str(action_id)] = {
                            "action_name": name,
                            "mean_joules": 0.0,
                            "median_joules": 0.0,
                            "mean_latency_sec": 0.0,
                            "effective_power_watts": 0.0,
                            "samples": 0,
                        }
                        continue

                    print(f"  Calibrating [{action_id}] {name}...")
                    energies: List[float] = []
                    latencies: List[float] = []

                    for i in range(self.iterations):
                        query = queries[i % len(queries)]
                        # Prepare realistic context BEFORE starting CodeCarbon task capture
                        state = self._prepare_state_for_action(engine, ds, query, action_id)

                        task_name = f"cal_{ds}_{action_id}_{i}"
                        t0 = time.perf_counter()
                        tracker.start_task(task_name)
                        try:
                            engine.step(state, action_id, argument=None)
                        except Exception as exc:
                            print(f"    Error running {name} (iter {i}): {exc}")
                        finally:
                            task = tracker.stop_task(task_name)
                            elapsed = time.perf_counter() - t0
                            energies.append(self._extract_joules(task))
                            latencies.append(elapsed)

                    mean_j = statistics.mean(energies) if energies else 0.0
                    med_j = statistics.median(energies) if energies else 0.0
                    mean_lat = statistics.mean(latencies) if latencies else 0.0
                    eff_w = mean_j / max(mean_lat, 1e-6)

                    print(
                        f"    -> mean={mean_j:.2f} J | median={med_j:.2f} J | "
                        f"latency={mean_lat:.2f} s | power={eff_w:.1f} W"
                    )
                    ds_costs[str(action_id)] = round(mean_j, 4)
                    ds_telemetry[str(action_id)] = {
                        "action_name": name,
                        "mean_joules": round(mean_j, 4),
                        "median_joules": round(med_j, 4),
                        "mean_latency_sec": round(mean_lat, 4),
                        "effective_power_watts": round(eff_w, 2),
                        "samples": len(energies),
                    }

                self.dataset_costs[ds] = ds_costs
                self.telemetry[ds] = ds_telemetry

            # Compute cross-dataset default averages
            self.default_costs = {}
            for action_id in actions.ALL_ACTION_IDS:
                key = str(action_id)
                vals = [tbl[key] for tbl in self.dataset_costs.values() if key in tbl]
                self.default_costs[key] = round(statistics.mean(vals), 4) if vals else 0.0
        finally:
            tracker.stop()
            payload = self.save()
            self._print_lambda_guidance()

        return payload

    def _print_lambda_guidance(self) -> None:
        """Print suggested joule_lambda sweep bracket based on calibrated HotpotQA delta-E."""
        ref = self.dataset_costs.get("hotpot") or self.default_costs
        if not ref:
            return
        e_2_1 = ref.get(str(actions.ACTION_RET_KEY), 0.0) + ref.get(str(actions.ACTION_GEN_LLM), 0.0)
        # Typical 2-subquery decomposition: DEC_LLM + 2*(RET_VEC + RSN_LLM + GEN_LLM) + GEN_LLM
        e_dec = (
            ref.get(str(actions.ACTION_DEC_LLM), 0.0)
            + 2.0 * (
                ref.get(str(actions.ACTION_RET_VEC), 0.0)
                + ref.get(str(actions.ACTION_RSN_LLM), 0.0)
                + ref.get(str(actions.ACTION_GEN_LLM), 0.0)
            )
            + ref.get(str(actions.ACTION_GEN_LLM), 0.0)
        )
        delta_e = max(e_dec - e_2_1, 1.0)
        print("\n=== Calibrated Lambda_J Sweep Guidance (Target: 0.02 to 0.35 of 1.0 reward) ===")
        print(f"  Est. [2->1]: {e_2_1:.1f} J | Est. 2-subquery Decompose: {e_dec:.1f} J | Delta E: {delta_e:.1f} J")
        for target_frac in (0.02, 0.07, 0.15, 0.35):
            print(f"  Target penalty {target_frac:.2f} -> --joule_lambda {target_frac / delta_e:.2e}")

    def save(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "datasets": self.dataset_costs,
            "default": self.default_costs,
            "telemetry": self.telemetry,
            "metadata": {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "slm_model": workers.SLM_NAME,
                "llm_model": workers.LLM_NAME,
                "index_type": "ephemeral" if self.use_ephemeral else self.index_type,
                "iterations": self.iterations,
                "warmup": self.warmup,
                "seed": self.seed,
            },
        }
        directory = os.path.dirname(self.output_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        reload_cost_table(self.output_path)
        print(f"Calibration complete. Per-dataset cost table saved to {self.output_path}")
        return payload
