import gc
import json
import logging
import os
import statistics
import time
from typing import Dict, List, Optional, Sequence

from codecarbon import EmissionsTracker

from src.agent import actions, workers
from src.agent.prompts import format_state_for_prompt
from src.data.loader import MixedStreamer
from src.env.cost_table import normalize_dataset_key, reload_cost_table
from src.env.energy import create_emissions_tracker, extract_task_energy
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
        director_model: Optional[str] = None,
        sft_adapter: Optional[str] = None,
        router_only: bool = False,
        base_cost_table: Optional[str] = None,
    ):
        self.datasets = [normalize_dataset_key(ds) for ds in datasets]
        self.iterations = max(1, int(iterations))
        self.warmup = max(0, int(warmup))
        self.index_type = index_type
        self.output_path = output_path
        self.use_ephemeral = use_ephemeral
        self.seed = seed
        self.director_model = director_model or os.getenv("DIRECTOR_MODEL", "Qwen/Qwen2.5-3B-Instruct")
        self.sft_adapter = sft_adapter
        self.router_only = router_only
        self.base_cost_table = base_cost_table or "data/meta/cost_table.json"

        self.dataset_costs: Dict[str, Dict[str, float]] = {}
        self.default_costs: Dict[str, float] = {}
        self.router_decision_joules: float = 0.0
        self.router_telemetry: Dict[str, object] = {}
        self.telemetry: Dict[str, Dict[str, Dict[str, object]]] = {}
        self.tracked_gpu_ids: Optional[List[int]] = None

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
        """Start process- and GPU-scoped CodeCarbon tracker while hiding SLURM_* env vars."""
        tracker, gpu_ids = create_emissions_tracker(
            measure_power_secs=15.0,
            tracking_mode="process",
        )
        self.tracked_gpu_ids = gpu_ids
        return tracker

    @staticmethod
    def _extract_energy(task) -> Dict[str, float]:
        return extract_task_energy(task)

    def _calibrate_router_decision(self, tracker: EmissionsTracker) -> None:
        """
        Profile a single Director/Orchestrator forward pass (Qwen/Qwen2.5-3B-Instruct,
        logits_to_keep=1) over realistic Step-0 and post-retrieval Step-1 prompts.
        Skipped in --ephemeral smoke-test mode to avoid downloading HF weights.
        """
        director_model_id = self.director_model
        if self.use_ephemeral:
            self.router_decision_joules = 0.0
            self.router_telemetry = {
                "model": director_model_id,
                "mean_joules": 0.0,
                "median_joules": 0.0,
                "mean_gpu_joules": 0.0,
                "mean_latency_sec": 0.0,
                "effective_power_watts": 0.0,
                "samples": 0,
            }
            return

        print(f"\n=== Calibrating Director/Orchestrator Decision Cost ({director_model_id}) ===")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(director_model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            director_model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        sft_adapter = self.sft_adapter if self.sft_adapter is not None else "models/green-rag-sft-v1"
        if sft_adapter and os.path.isdir(sft_adapter):
            try:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, sft_adapter)
                print(f"  Attached SFT LoRA adapter from {sft_adapter} for realistic routing FLOPs.")
            except Exception as exc:
                logger.warning("Could not attach SFT adapter for router calibration (%s); profiling base model.", exc)
        model.eval()

        # Build representative Step-0 (short) and Step-1 (post-retrieval with 5 docs) prompts
        st_short = create_initial_state(
            "Which director of the romantic comedy Big Stone Gap is based in New York?",
            dataset="hotpot",
        )
        st_long = create_initial_state(
            "Which director of the romantic comedy Big Stone Gap is based in New York?",
            dataset="hotpot",
        )
        st_long["documents"] = [
            {
                "title": f"Retrieved Passage {k+1}",
                "content": (
                    "Big Stone Gap is a 2014 American romantic comedy film written and directed by "
                    "Adriana Trigiani, based on her 2000 bestselling novel of the same name. "
                    "Adriana Trigiani is an Italian American bestselling author, television writer, "
                    "film director, and entrepreneur based in Greenwich Village, New York City."
                ),
            }
            for k in range(5)
        ]
        prompts = [
            format_state_for_prompt(st_short, max_steps=15) + " Action: ",
            format_state_for_prompt(st_long, max_steps=15) + " Action: ",
        ]

        # Untimed warm-up passes
        for w in range(max(2, self.warmup)):
            inp = tokenizer(prompts[w % len(prompts)], return_tensors="pt").to(device)
            with torch.no_grad():
                _ = model(**inp, logits_to_keep=1).logits[0, -1, :]
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        # Measured single-decision passes (batch of 10 forward passes per task for clean CodeCarbon resolution)
        batch_passes = 10
        energies: List[float] = []
        gpu_energies: List[float] = []
        latencies: List[float] = []

        for i in range(self.iterations):
            task_name = f"cal_router_{i}"
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            tracker.start_task(task_name)
            try:
                for p_idx in range(batch_passes):
                    inp = tokenizer(prompts[(i + p_idx) % len(prompts)], return_tensors="pt").to(device)
                    with torch.no_grad():
                        _ = model(**inp, logits_to_keep=1).logits[0, -1, :]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            finally:
                task = tracker.stop_task(task_name)
                elapsed = (time.perf_counter() - t0) / batch_passes
                parts = self._extract_energy(task)
                energies.append(parts["total_joules"] / batch_passes)
                gpu_energies.append(parts["gpu_joules"] / batch_passes)
                latencies.append(elapsed)

        mean_j = statistics.mean(energies) if energies else 0.0
        med_j = statistics.median(energies) if energies else 0.0
        mean_gpu_j = statistics.mean(gpu_energies) if gpu_energies else 0.0
        mean_lat = statistics.mean(latencies) if latencies else 0.0
        eff_w = mean_j / max(mean_lat, 1e-6)

        self.router_decision_joules = round(mean_j, 4)
        self.router_telemetry = {
            "model": director_model_id,
            "mean_joules": round(mean_j, 4),
            "median_joules": round(med_j, 4),
            "mean_gpu_joules": round(mean_gpu_j, 4),
            "mean_latency_sec": round(mean_lat, 4),
            "effective_power_watts": round(eff_w, 2),
            "samples": len(energies) * batch_passes,
        }
        print(
            f"  [ROUTER_DECISION] mean={mean_j:.2f} J (GPU={mean_gpu_j:.2f} J) | "
            f"median={med_j:.2f} J | latency={mean_lat*1000:.1f} ms | power={eff_w:.1f} W"
        )

        # Free VRAM before Ollama worker calibration runs
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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
            # 0. Calibrate Director/Orchestrator decision forward pass before loading large indices/Ollama models
            self._calibrate_router_decision(tracker)

            if self.router_only:
                if not os.path.isfile(self.base_cost_table):
                    raise FileNotFoundError(
                        f"--router-only requires an existing base cost table at {self.base_cost_table}"
                    )
                with open(self.base_cost_table, "r", encoding="utf-8") as f:
                    base_payload = json.load(f)
                self.dataset_costs = base_payload.get("datasets", {})
                self.default_costs = base_payload.get("default", {})
                base_telem = base_payload.get("telemetry", {})
                self.telemetry = {k: v for k, v in base_telem.items() if k != "router_decision"}
                print(f"Reused worker action costs from {self.base_cost_table} (--router-only).")
            else:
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
                        gpu_energies: List[float] = []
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
                                parts = self._extract_energy(task)
                                energies.append(parts["total_joules"])
                                gpu_energies.append(parts["gpu_joules"])
                                latencies.append(elapsed)

                        mean_j = statistics.mean(energies) if energies else 0.0
                        med_j = statistics.median(energies) if energies else 0.0
                        mean_gpu_j = statistics.mean(gpu_energies) if gpu_energies else 0.0
                        mean_lat = statistics.mean(latencies) if latencies else 0.0
                        eff_w = mean_j / max(mean_lat, 1e-6)

                        print(
                            f"    -> mean={mean_j:.2f} J (GPU={mean_gpu_j:.2f} J) | median={med_j:.2f} J | "
                            f"latency={mean_lat:.2f} s | power={eff_w:.1f} W"
                        )
                        ds_costs[str(action_id)] = round(mean_j, 4)
                        ds_telemetry[str(action_id)] = {
                            "action_name": name,
                            "mean_joules": round(mean_j, 4),
                            "median_joules": round(med_j, 4),
                            "mean_gpu_joules": round(mean_gpu_j, 4),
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
            if self.dataset_costs:
                payload = self.save()
                self._print_lambda_guidance()
            else:
                payload = {}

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
            "router_decision": self.router_decision_joules,
            "telemetry": {
                **self.telemetry,
                "router_decision": self.router_telemetry,
            },
            "metadata": {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "director_model": self.director_model,
                "slm_model": workers.SLM_NAME,
                "llm_model": workers.LLM_NAME,
                "index_type": "ephemeral" if self.use_ephemeral else self.index_type,
                "iterations": self.iterations,
                "warmup": self.warmup,
                "seed": self.seed,
                "tracking_mode": "process",
                "tracked_gpu_ids": self.tracked_gpu_ids,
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
