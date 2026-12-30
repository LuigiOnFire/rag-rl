"""
Unit tests for the GreenRAG / CostAware-RAG GRPO pipeline.

Runs with Python's standard `unittest` runner (`python3 -m unittest discover -s tests -v`),
stubbing heavy optional ML dependencies when executed in a lightweight environment.
"""

import ast
import gzip
import importlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import yaml
except ImportError:
    def _fallback_parse_yaml_params(stream):
        text = stream.read() if hasattr(stream, "read") else str(stream)
        params = {}
        in_params = False
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if line.startswith("parameters:"):
                in_params = True
                continue
            if in_params:
                if not line.startswith(" "):
                    break
                m = re.match(r"^  ([A-Za-z0-9_]+):\s*$", line)
                if m:
                    params[m.group(1)] = {}
        return {"parameters": params}

    yaml = types.SimpleNamespace(safe_load=_fallback_parse_yaml_params)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_stub_modules():
    """Install lightweight stubs only for optional heavy deps not installed locally."""

    def _stub_module(name, attrs=None):
        if name in sys.modules:
            return sys.modules[name]
        try:
            return importlib.import_module(name)
        except Exception:
            mod = types.ModuleType(name)
            for k, v in (attrs or {}).items():
                setattr(mod, k, v)
            sys.modules[name] = mod
            return mod

    # Minimal numpy stub if missing
    if importlib.util.find_spec("numpy") is None and "numpy" not in sys.modules:
        _stub_module("numpy", {
            "mean": lambda xs: sum(xs) / len(xs) if xs else 0.0,
            "median": lambda xs: sorted(xs)[len(xs) // 2] if xs else 0.0,
            "dot": lambda a, b: [sum(x * y for x, y in zip(row, b)) for row in a],
            "argsort": lambda xs: sorted(range(len(xs)), key=lambda i: xs[i]),
            "ndarray": list,
        })

    # Minimal torch stub if missing
    if importlib.util.find_spec("torch") is None and "torch" not in sys.modules:
        class _FakeTensor:
            def __init__(self, data, dtype=None, device="cpu"):
                self.data = data if isinstance(data, list) else (list(data) if isinstance(data, tuple) else data)
                self.dtype = dtype
                self.device = device

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                if isinstance(idx, slice):
                    return _FakeTensor(self.data[idx], self.dtype, self.device)
                if isinstance(idx, _FakeTensor):
                    return _FakeTensor([self.data[i] for i in idx.data], self.dtype, self.device)
                val = self.data[idx]
                return _FakeTensor(val, self.dtype, self.device)

            def __setitem__(self, idx, val):
                if isinstance(idx, slice):
                    indices = range(*idx.indices(len(self.data)))
                    for i in indices:
                        self.data[i] = val
                elif isinstance(idx, list):
                    for i in idx:
                        self.data[i] = val
                else:
                    self.data[idx] = val

            def __eq__(self, other):
                other_data = other.data if isinstance(other, _FakeTensor) else other
                if isinstance(other_data, list):
                    return _FakeTensor([a == b for a, b in zip(self.data, other_data)], bool, self.device)
                return _FakeTensor([a == other_data for a in self.data], bool, self.device)

            def __invert__(self):
                return _FakeTensor([not bool(x) for x in self.data], bool, self.device)

            def clone(self):
                if isinstance(self.data, list) and self.data and isinstance(self.data[0], list):
                    return _FakeTensor([list(r) for r in self.data], self.dtype, self.device)
                return _FakeTensor(list(self.data) if isinstance(self.data, list) else self.data, self.dtype, self.device)

            def float(self):
                return _FakeTensor([float(x) for x in self.data], float, self.device)

            def masked_fill(self, mask, value):
                m = mask.data if isinstance(mask, _FakeTensor) else mask
                return _FakeTensor([value if flag else x for x, flag in zip(self.data, m)], self.dtype, self.device)

            def detach(self):
                return self

            def to(self, device):
                self.device = device
                return self

            def item(self):
                return self.data[0] if isinstance(self.data, list) else self.data

        class _NoGrad:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        import math

        def _log_softmax(t, dim=-1):
            m = max(t.data)
            exps = [math.exp(x - m) for x in t.data]
            s = sum(exps)
            return _FakeTensor([x - m - math.log(s) for x in t.data], float, t.device)

        def _softmax(t, dim=-1):
            m = max(t.data)
            exps = [math.exp(x - m) for x in t.data]
            s = sum(exps)
            return _FakeTensor([e / s for e in exps], float, t.device)

        class _DummyLambdaLR:
            def __init__(self, optimizer, lr_lambda):
                self.optimizer = optimizer
                self.lr_lambda = lr_lambda

        torch_nn = _stub_module("torch.nn", {
            "Dropout": type("Dropout", (), {}),
            "Linear": type("Linear", (), {}),
            "Module": type("Module", (), {}),
            "init": types.SimpleNamespace(zeros_=lambda x: x),
        })
        torch_nn_f = _stub_module("torch.nn.functional", {"log_softmax": _log_softmax, "softmax": _softmax})
        torch_optim = _stub_module("torch.optim", {"AdamW": object})
        torch_sched = _stub_module("torch.optim.lr_scheduler", {"LambdaLR": _DummyLambdaLR})
        torch_mod = _stub_module("torch", {
            "Tensor": _FakeTensor,
            "tensor": lambda data, dtype=None, device="cpu": _FakeTensor(data, dtype=dtype, device=device),
            "zeros": lambda n, dtype=None, device="cpu": _FakeTensor([False] * n if dtype is bool else [0.0] * n, dtype=dtype, device=device),
            "ones": lambda n, dtype=None, device="cpu": (
                _FakeTensor([[1] * n[1] for _ in range(n[0])], dtype=dtype, device=device)
                if isinstance(n, tuple)
                else _FakeTensor([True] * n if dtype is bool else [1.0] * n, dtype=dtype, device=device)
            ),
            "all": lambda t: all(t.data),
            "argmax": lambda t: _FakeTensor(max(range(len(t.data)), key=lambda i: t.data[i])),
            "softmax": _softmax,
            "multinomial": lambda probs, num_samples=1: (_ for _ in ()).throw(AssertionError("multinomial should not be called at temperature=0")),
            "no_grad": _NoGrad,
            "manual_seed": lambda s: None,
            "bool": bool,
            "long": int,
            "float32": float,
            "bfloat16": float,
            "device": str,
            "cuda": types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None, manual_seed_all=lambda s: None),
            "nn": torch_nn,
            "optim": torch_optim,
        })
        torch_nn.functional = torch_nn_f
        torch_optim.lr_scheduler = torch_sched
        _ = torch_mod

    if importlib.util.find_spec("ollama") is None:
        _stub_module("ollama", {"chat": lambda **kwargs: {"message": {"content": ""}}})
    if importlib.util.find_spec("codecarbon") is None:
        class _DummyTracker:
            def __init__(self, **kwargs):
                pass
            def start(self):
                pass
            def stop(self):
                pass
            def start_task(self, name):
                pass
            def stop_task(self, name):
                return types.SimpleNamespace(energy_consumed=0.0)
        _stub_module("codecarbon", {"EmissionsTracker": _DummyTracker})
    if importlib.util.find_spec("rank_bm25") is None:
        class _DummyBM25:
            def __init__(self, corpus):
                self.corpus = corpus
            def get_top_n(self, query, docs, n=3):
                return docs[:n]
        _stub_module("rank_bm25", {"BM25Okapi": _DummyBM25})
    if importlib.util.find_spec("sentence_transformers") is None:
        class _DummyST:
            def __init__(self, *args, **kwargs):
                pass
            def encode(self, texts, **kwargs):
                if isinstance(texts, str):
                    return [1.0, 0.0]
                return [[1.0, 0.0] for _ in texts]
        _stub_module("sentence_transformers", {"SentenceTransformer": _DummyST})
    if importlib.util.find_spec("datasets") is None:
        _stub_module("datasets", {"Dataset": object, "load_dataset": lambda *a, **kw: None})
    if importlib.util.find_spec("transformers") is None:
        class _DummyCollator:
            def __init__(self, tokenizer=None, mlm=False):
                self.tokenizer = tokenizer
                self.mlm = mlm
            def torch_call(self, examples):
                import torch
                seqs = [e["input_ids"] if isinstance(e, dict) else e for e in examples]
                return {"labels": torch.tensor([list(s) for s in seqs])}
        _stub_module("transformers", {
            "AutoTokenizer": object,
            "AutoModelForCausalLM": object,
            "DataCollatorForLanguageModeling": _DummyCollator,
        })
    if importlib.util.find_spec("peft") is None:
        _stub_module("peft", {"LoraConfig": object, "get_peft_model": object, "PeftModel": object})
    if importlib.util.find_spec("trl") is None:
        _stub_module("trl", {})
        _stub_module("trl.trainer", {})
        _stub_module("trl.trainer.sft_trainer", {"SFTTrainer": object})
        _stub_module("trl.trainer.sft_config", {"SFTConfig": object})
    if importlib.util.find_spec("wandb") is None:
        _stub_module("wandb", {"init": lambda **kw: None, "log": lambda *a, **kw: None})
    if importlib.util.find_spec("requests") is None:
        _stub_module("requests", {"get": lambda *a, **kw: None, "exceptions": types.SimpleNamespace(HTTPError=Exception)})
    if importlib.util.find_spec("tqdm") is None:
        _stub_module("tqdm", {"tqdm": lambda x, **kw: x})


_ensure_stub_modules()


def _load_script_module(rel_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(REPO_ROOT / rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestSoftJudge(unittest.TestCase):
    def test_refusal_word_boundaries(self):
        from src.oracle.judge import SoftJudge

        judge = SoftJudge()
        # True refusals must fail
        for bad in ("", "None", "null", "I don't know", "No relevant information found."):
            ok, reason = judge.judge(bad, "Paris", "What is the capital of France?")
            self.assertFalse(ok, f"Expected refusal failure for {bad!r}")
            self.assertEqual(reason, "Refusal")

        # Valid answers containing "none" or "null" as substrings must NOT be treated as refusals
        ok_anemone, _ = judge.judge("Sea anemone", "Sea anemone", "What animal lives with clownfish?")
        self.assertTrue(ok_anemone)

        ok_annulled, _ = judge.judge("annulled", "annulled", "What happened to the marriage?")
        self.assertTrue(ok_annulled)


class TestWorkers(unittest.TestCase):
    def test_generate_grade_distinguishes_irrelevant(self):
        from src.agent import workers
        from src.env.state import create_initial_state

        state = create_initial_state("Who wrote Hamlet?")
        with mock.patch.object(workers.slm_worker, "generate", return_value="Irrelevant"):
            label, meta = workers.generate_grade(state, "Unrelated doc", use_llm=False)
            self.assertEqual(label, "Irrelevant")
            self.assertIn("input_size", meta)

        with mock.patch.object(workers.slm_worker, "generate", return_value="Relevant"):
            label, _ = workers.generate_grade(state, "Shakespeare wrote Hamlet", use_llm=False)
            self.assertEqual(label, "Relevant")

    def test_generate_rewrite_always_returns_tuple(self):
        from src.agent import workers
        from src.env.state import create_initial_state

        state = create_initial_state("Simple question")
        res = workers.generate_rewrite(state)
        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0], "")
        self.assertEqual(res[1], {"input_size": 0, "output_size": 0})


class TestRetrieverAndEngine(unittest.TestCase):
    def test_openai_api_key_not_clobbered(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-user-key"}, clear=False):
            import src.env.retriever as ret_mod
            importlib.reload(ret_mod)
            self.assertEqual(os.environ["OPENAI_API_KEY"], "sk-user-key")

    def test_resolve_dense_paths_squad_dpr_alias(self):
        from src.env.retriever import GlobalRetriever

        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                os.makedirs("data/meta", exist_ok=True)
                Path("data/meta/retriever_dense_squad_wiki_hnsw.faiss").write_bytes(b"idx")
                Path("data/meta/squad_wiki_corpus.pkl").write_bytes(b"pkl")

                dense_path, text_path = GlobalRetriever._resolve_dense_paths("dpr_wiki", "hnsw")
                self.assertEqual(dense_path, "data/meta/retriever_dense_squad_wiki_hnsw.faiss")
                self.assertEqual(text_path, "data/meta/squad_wiki_corpus.pkl")
            finally:
                os.chdir(orig_cwd)

    def test_unknown_corpus_and_missing_dense_raise_exceptions(self):
        from src.env import retriever as ret_mod

        fake_searcher = mock.MagicMock()
        with mock.patch.object(ret_mod, "LuceneSearcher", fake_searcher):
            with self.assertRaises(ValueError):
                ret_mod.GlobalRetriever(corpus_type="bogus_corpus", use_dense=False)

            with tempfile.TemporaryDirectory() as tmp:
                orig_cwd = os.getcwd()
                os.chdir(tmp)
                try:
                    with self.assertRaises(FileNotFoundError):
                        ret_mod.GlobalRetriever(corpus_type="fullwiki", use_dense=True)
                finally:
                    os.chdir(orig_cwd)

    def test_engine_preserves_slurm_env_and_int_subquery_ids(self):
        from src.agent import actions, workers
        from src.env.engine import GreenEngine
        from src.env.retriever import EphemeralRetriever
        from src.env.state import create_initial_state

        retriever = EphemeralRetriever(["Paris: Capital of France."])
        with mock.patch.dict(os.environ, {"SLURM_JOB_ID": "123456"}, clear=False):
            engine = GreenEngine(retriever=retriever, offline_energy=False)
            self.assertEqual(os.environ.get("SLURM_JOB_ID"), "123456")
            engine.stop()

        offline_engine = GreenEngine(retriever=retriever, offline_energy=True)
        state = create_initial_state("Compare A and B", dataset="squad")
        with mock.patch.object(workers, "generate_plan", return_value=("1. What is A?\n2. What is B?", {"input_size": 10, "output_size": 8})):
            next_state = offline_engine.step(state, actions.ACTION_DEC_LLM)

        self.assertEqual(len(next_state["subqueries"]), 2)
        self.assertIsInstance(next_state["subqueries"][0]["id"], int)
        self.assertGreater(next_state["total_joules"], 0.0)


class TestDataLoaders(unittest.TestCase):
    def test_nq_deterministic_seed_and_stable_ids(self):
        import random
        import src.data.nq as nq_mod

        class _FakeHFDataset:
            def __init__(self, rows):
                self.rows = list(rows)
            def __len__(self):
                return len(self.rows)
            def __iter__(self):
                return iter(self.rows)
            def add_column(self, name, vals):
                return _FakeHFDataset([{**r, name: v} for r, v in zip(self.rows, vals)])
            def select(self, rng):
                return _FakeHFDataset([self.rows[i] for i in rng])
            def shuffle(self, seed=None):
                rows = list(self.rows)
                r = random.Random(seed)
                r.shuffle(rows)
                return _FakeHFDataset(rows)

        fake_rows = [{"question": f"Q{i}", "answer": [f"A{i}"]} for i in range(10)]
        with mock.patch.object(nq_mod, "load_dataset", return_value=_FakeHFDataset(fake_rows)):
            streamer = nq_mod.NQStreamer(split="validation", limit=50)  # limit > len safely clamped
            run1 = list(streamer.stream(shuffle=True, seed=42))
            run2 = list(streamer.stream(shuffle=True, seed=42))
            self.assertEqual(run1, run2)
            for item in run1:
                q_num = item["question"][1:]
                self.assertEqual(item["id"], f"nq_validation_{q_num}")

    def test_musique_and_twowiki_accept_seed_via_mixed_streamer(self):
        import src.data.musique as m_mod
        import src.data.twowiki as t_mod
        from src.data.loader import MixedStreamer

        class _FakeHFDataset:
            def __init__(self, rows):
                self.rows = list(rows)
            def __len__(self):
                return len(self.rows)
            def __iter__(self):
                return iter(self.rows)
            def select(self, rng):
                return _FakeHFDataset([self.rows[i] for i in rng])
            def shuffle(self, seed=None):
                return _FakeHFDataset(list(reversed(self.rows)))

        m_rows = [{"id": "m1", "question": "MQ1", "answer": "MA1"}]
        t_rows = [{"_id": "t1", "question": "TQ1", "answer": "TA1"}]
        with mock.patch.object(m_mod, "load_dataset", return_value=_FakeHFDataset(m_rows)), \
             mock.patch.object(t_mod, "load_dataset", return_value=_FakeHFDataset(t_rows)):
            ms = MixedStreamer(dataset_names=["musique", "twowiki"], limit=5, shuffle=True, seed=42)
            out = list(ms.stream())
            self.assertEqual(len(out), 2)
            self.assertEqual({x["dataset"] for x in out}, {"musique", "twowiki"})


class TestOracleSearch(unittest.TestCase):
    def test_decompose_once_and_best_cost(self):
        from src.agent import actions, workers
        from src.env.retriever import EphemeralRetriever
        from src.env.state import create_initial_state
        from src.oracle.search import OracleSearch

        retriever = EphemeralRetriever(["Paris: Capital of France."])
        search = OracleSearch(retriever)
        state = create_initial_state("What is the capital of France?")

        # After a non-decompose step, decompose should still be allowed when decompose_once=True
        state_after_ret = dict(state)
        state_after_ret["history"] = [{"action_id": actions.ACTION_RET_KEY}]
        self.assertIn(actions.ACTION_DEC_LLM, search.get_valid_actions(state_after_ret))

        # After a decompose step, decompose should be disallowed when decompose_once=True
        state_after_dec = dict(state)
        state_after_dec["history"] = [{"action_id": actions.ACTION_DEC_LLM}]
        self.assertNotIn(actions.ACTION_DEC_LLM, search.get_valid_actions(state_after_dec))

        # Solving populates best_cost
        with mock.patch.object(workers, "generate_answer", return_value=("Paris", {"input_size": 5, "output_size": 1})):
            sol, debug = search.solve(state, "Paris", max_depth=1)
        self.assertIsNotNone(sol)
        self.assertTrue(debug["solved"])
        self.assertIsNotNone(debug["best_cost"])
        self.assertGreater(debug["best_cost"], 0.0)


class TestPipelineScripts(unittest.TestCase):
    def test_corpus_tsv_skips_header(self):
        mod = _load_script_module("scripts/00_build_corpus.py", "build_corpus_mod")
        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "psgs.tsv.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as f:
                f.write("id\ttext\ttitle\n")
                f.write("1\tParis is the capital.\tFrance\n")
                f.write("2\tRome is the capital.\tItaly\n")
            docs = list(mod.stream_squad_wiki_tsv(str(gz_path)))
            self.assertEqual(docs, ["France: Paris is the capital.", "Italy: Rome is the capital."])

    def test_sft_collator_masks_up_to_last_action_template(self):
        mod = _load_script_module("scripts/03_train_sft.py", "train_sft_mod")

        class _ToyTokenizer:
            def __init__(self):
                self.vocab = {"History": 1, "Action:": 2, "RET": 3, "Docs": 4, "1": 5, "<eos>": 6}
                self.pad_token_id = 0
            def encode(self, text, add_special_tokens=False):
                if "Action:" in text:
                    return [2]
                return [self.vocab.get(text, 99)]
            def pad(self, examples, return_tensors="pt", pad_to_multiple_of=None):
                import torch
                seqs = [e["input_ids"] if isinstance(e, dict) else e for e in examples]
                return {"input_ids": torch.tensor(seqs, dtype=torch.long)}

        collator = mod.CompletionOnlyCollator(tokenizer=_ToyTokenizer(), response_template="Action:")
        # Sequence contains two "Action:" tokens: index 1 (inside history) and index 4 (final target prompt)
        seq = [1, 2, 3, 4, 2, 5, 6]
        out = collator.torch_call([{"input_ids": seq}])
        masked = out["labels"][0]
        masked_list = masked.tolist() if hasattr(masked, "tolist") else masked.data
        self.assertEqual(masked_list, [-100, -100, -100, -100, -100, 5, 6])

        # Truncated sequence whose final "Action: <id>" was clipped off, leaving >4 prompt tokens after history's "Action:"
        truncated_seq = [1, 2, 3, 4, 4, 4, 4, 4, 4]
        out_trunc = collator.torch_call([{"input_ids": truncated_seq}])
        masked_trunc = out_trunc["labels"][0]
        masked_trunc_list = masked_trunc.tolist() if hasattr(masked_trunc, "tolist") else masked_trunc.data
        self.assertEqual(masked_trunc_list, [-100] * len(truncated_seq))

    def test_director_model_decoupled_from_ollama_slm_model(self):
        ollama_gguf = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest"
        with mock.patch.dict(os.environ, {"SLM_MODEL": ollama_gguf}, clear=False):
            os.environ.pop("DIRECTOR_MODEL", None)
            sft_mod = _load_script_module("scripts/03_train_sft.py", "sft_decouple_mod")
            loop_mod = _load_script_module("scripts/04_test_loop.py", "loop_decouple_mod")
            grpo_mod = _load_script_module("scripts/05_train_grpo.py", "grpo_decouple_mod")
            zero_mod = _load_script_module("scripts/05b_train_grpo_zero.py", "zero_decouple_mod")
            eval_mod = _load_script_module("scripts/06_eval_checkpoints.py", "eval_decouple_mod")

            self.assertEqual(sft_mod.BASE_MODEL, "Qwen/Qwen2.5-3B-Instruct")
            self.assertEqual(loop_mod.BASE_MODEL, "Qwen/Qwen2.5-3B-Instruct")
            self.assertEqual(grpo_mod.BASE_MODEL_ID, "Qwen/Qwen2.5-3B-Instruct")
            self.assertEqual(zero_mod.BASE_MODEL_ID, "Qwen/Qwen2.5-3B-Instruct")
            self.assertEqual(eval_mod.BASE_MODEL_ID, "Qwen/Qwen2.5-3B-Instruct")

    def test_cost_table_reads_calibrated_json_and_calibrator_saves_schema(self):
        from src.agent import actions
        from src.env import cost_table
        from src.oracle.calibrator import EnergyCalibrator

        with tempfile.TemporaryDirectory() as tmp:
            cal_path = os.path.join(tmp, "cost_table.json")
            calibrator = EnergyCalibrator(
                datasets=("hotpot", "squad"),
                iterations=1,
                warmup=0,
                output_path=cal_path,
                use_ephemeral=True,
            )
            payload = calibrator.run()
            self.assertIn("datasets", payload)
            self.assertIn("hotpot", payload["datasets"])
            self.assertIn("squad", payload["datasets"])

            # Write distinct per-dataset calibrated numbers + router_decision and verify getters read them
            custom = {
                "datasets": {
                    "hotpot": {"0": 12.5, "3": 88.0},
                    "squad": {"0": 9.0, "3": 140.0},
                },
                "default": {"0": 10.75, "3": 114.0},
                "router_decision": 18.5,
            }
            with open(cal_path, "w", encoding="utf-8") as f:
                json.dump(custom, f)
            cost_table._CACHE["mtime"] = None
            cost_table.reload_cost_table(cal_path)

            self.assertAlmostEqual(
                cost_table.get_offline_step_joules("hotpot", actions.ACTION_RET_VEC, cost_table_path=cal_path),
                88.0,
            )
            self.assertAlmostEqual(
                cost_table.get_offline_step_joules("squad", actions.ACTION_RET_VEC, cost_table_path=cal_path),
                140.0,
            )
            self.assertAlmostEqual(
                cost_table.get_offline_step_joules("nq", actions.ACTION_RET_VEC, cost_table_path=cal_path),
                114.0,
            )
            self.assertAlmostEqual(
                cost_table.get_router_decision_joules(cost_table_path=cal_path),
                18.5,
            )

    def test_codecarbon_gpu_id_resolution_scopes_to_allocated_gpu(self):
        from src.env.energy import resolve_allocated_gpu_ids

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2", "SLURM_JOB_GPUS": "0,1"}, clear=False):
            self.assertEqual(resolve_allocated_gpu_ids(), [2])
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "SLURM_STEP_GPUS": "1,3"}, clear=False):
            self.assertEqual(resolve_allocated_gpu_ids(), [1, 3])
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "none", "SLURM_STEP_GPUS": "", "SLURM_JOB_GPUS": ""}, clear=False):
            self.assertIsNone(resolve_allocated_gpu_ids())

    def test_multicorpus_engine_and_dec_rsn_strategy_persistence(self):
        from src.agent import actions, workers
        from src.env.engine import GreenEngine, MultiCorpusEngine
        from src.env.retriever import EphemeralRetriever
        from src.env.state import create_initial_state

        ret_hotpot = EphemeralRetriever(["HotpotDoc: Fact A"])
        ret_squad = EphemeralRetriever(["SquadDoc: Fact B"])
        eng_hotpot = GreenEngine(retriever=ret_hotpot, offline_energy=True)
        eng_squad = GreenEngine(retriever=ret_squad, offline_energy=True)
        multi = MultiCorpusEngine({"fullwiki": eng_hotpot, "squad_wiki": eng_squad})

        with mock.patch.object(workers, "generate_query_for_keyword_search", return_value=("fact", {"input_size": 3, "output_size": 1})):
            st_hp = multi.step(create_initial_state("Q1", dataset="hotpot"), actions.ACTION_RET_KEY)
            st_sq = multi.step(create_initial_state("Q2", dataset="squad"), actions.ACTION_RET_KEY)
            st_nq = multi.step(create_initial_state("Q3", dataset="nq"), actions.ACTION_RET_KEY)

        self.assertEqual(st_hp["documents"][0]["title"], "HotpotDoc")
        self.assertEqual(st_sq["documents"][0]["title"], "SquadDoc")
        self.assertEqual(st_nq["documents"][0]["title"], "SquadDoc")

        # Verify DEC_RSN persists its reasoning trace into state['strategy']
        dec_out = "First find X, then verify Y.\n---SUBQUERIES---\n1. What is X?\n2. What is Y?"
        with mock.patch.object(workers, "generate_plan", return_value=(dec_out, {"input_size": 10, "output_size": 15})):
            st_dec = eng_hotpot.step(create_initial_state("Complex Q", dataset="hotpot"), actions.ACTION_DEC_RSN)
        self.assertEqual(st_dec["strategy"], "First find X, then verify Y.")
        self.assertEqual(len(st_dec["subqueries"]), 2)

    def test_multiref_judge_and_waterfall_has_2_1(self):
        from src.agent import actions
        from src.oracle.judge import SoftJudge
        from src.oracle.search import WaterfallOracle

        judge = SoftJudge()
        ok, _ = judge.judge("NYC", ["New York City", "NYC"], "Where is Central Park?")
        self.assertTrue(ok)
        self.assertIn([actions.ACTION_RET_KEY, actions.ACTION_GEN_LLM], WaterfallOracle.STRATEGIES)
        # Single-hop and multi-hop IRCoT strategies should be present for post-retrieval recovery
        self.assertIn(
            [actions.ACTION_RET_KEY, actions.ACTION_RSN_SLM, actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM],
            WaterfallOracle.STRATEGIES,
        )
        self.assertIn(
            [
                actions.ACTION_RET_KEY,
                actions.ACTION_RSN_SLM,
                actions.ACTION_RET_VEC,
                actions.ACTION_RSN_SLM,
                actions.ACTION_RET_KEY,
                actions.ACTION_GEN_LLM,
            ],
            WaterfallOracle.STRATEGIES,
        )

    def test_grpo_sweep_yaml_matches_cli_and_greedy_argmax(self):
        grpo_mod = _load_script_module("scripts/05_train_grpo.py", "train_grpo_mod")

        # 1. Verify every parameter in grpo_sweep.yaml is declared in 05_train_grpo.py's ArgumentParser
        with open(REPO_ROOT / "grpo_sweep.yaml", "r", encoding="utf-8") as f:
            sweep_cfg = yaml.safe_load(f)
        src_text = (REPO_ROOT / "scripts/05_train_grpo.py").read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        cli_flags = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        cli_flags.add(arg.value)
        for param in sweep_cfg["parameters"]:
            self.assertIn(f"--{param}", cli_flags, f"grpo_sweep.yaml param --{param} missing from 05_train_grpo.py")
        for expected_flag in (
            "--tb_dir", "--no_tb", "--save_every", "--save_steps", "--eval_every",
            "--seed", "--lr_schedule", "--min_lr", "--use-action-mask", "--force-trajectory",
            "--uniform-returns", "--no-kl-decoupling",
        ):
            self.assertIn(expected_flag, cli_flags, f"Expected CLI flag {expected_flag} missing from 05_train_grpo.py")

        # Verify standalone GRPO-Zero script parses cleanly and has no SFT dependency
        zero_text = (REPO_ROOT / "scripts/05b_train_grpo_zero.py").read_text(encoding="utf-8")
        self.assertNotIn("SFT_MODEL_PATH", zero_text)
        ast.parse(zero_text)

        # 2. Verify Energy-Discounted SMDP Bellman causal returns strip sunk energy,
        #    preserve strict positivity in (0, 1], and satisfy exact multiplicative recursion
        import math
        traj = [{"step_joules": 300.0}, {"step_joules": 500.0}]
        returns = grpo_mod.compute_causal_returns(traj, root_reward=math.exp(-1e-4 * 800.0), is_correct=True, joule_lambda=1e-4)
        self.assertAlmostEqual(returns[0], math.exp(-1e-4 * 800.0))
        self.assertAlmostEqual(returns[1], math.exp(-1e-4 * 500.0))
        self.assertAlmostEqual(returns[0], math.exp(-1e-4 * 300.0) * returns[1])

        # High-lambda / high-energy correctness dominance: reward stays strictly in (0, 1] > -0.10
        r_high, ok_high = grpo_mod.compute_reward(
            {"answer": "Paris", "status": "SOLVED", "total_joules": 5000.0},
            ground_truth="Paris",
            question="What is the capital of France?",
            format_valid=True,
            joule_lambda=1.8e-3,
        )
        self.assertTrue(ok_high)
        self.assertGreater(r_high, 0.0)
        self.assertAlmostEqual(r_high, math.exp(-1.8e-3 * 5000.0))

        # Verify GRPO-Zero stays in sync on energy-discounted causal returns
        zero_mod = _load_script_module("scripts/05b_train_grpo_zero.py", "train_grpo_zero_mod")
        z_returns = zero_mod.compute_causal_returns(traj, root_reward=math.exp(-1e-4 * 800.0), is_correct=True, joule_lambda=1e-4)
        self.assertAlmostEqual(z_returns[0], returns[0])
        self.assertAlmostEqual(z_returns[1], returns[1])

        adv_uniform, all_ok = grpo_mod.compute_step_advantages(
            trajectories=[traj, [{"step_joules": 200.0}]],
            rewards=[math.exp(-1e-4 * 800.0), math.exp(-1e-4 * 200.0)],
            correct_flags=[True, True],
            joule_lambda=1e-4,
            no_force_trajectory=True,
            uniform_returns=True,
        )
        self.assertTrue(all_ok)
        self.assertAlmostEqual(adv_uniform[0][0], adv_uniform[0][1])

        # 3. Verify unmasked default vs contingency action mask
        from src.env.state import create_initial_state
        st0 = create_initial_state("Test Q")
        unmasked = grpo_mod.build_action_mask(st0, "cpu", use_action_mask=False)
        masked = grpo_mod.build_action_mask(st0, "cpu", use_action_mask=True)
        unmasked_list = unmasked.tolist() if hasattr(unmasked, "tolist") else unmasked.data
        masked_list = masked.tolist() if hasattr(masked, "tolist") else masked.data
        self.assertEqual(unmasked_list, [True] * 9)
        self.assertFalse(masked_list[8])  # ACTION_FAIL masked at step 0 under contingency mask

        # 4. Verify cosine LR scheduler (including absolute --min_lr & Stage-2 per-stage warmup) and save_steps parser
        self.assertEqual(grpo_mod.parse_save_steps("500, 750,1000"), {500, 750, 1000})
        sched = grpo_mod.build_lr_scheduler(
            optimizer=None, total_steps=800, gradient_accum=8, start_step=0,
            lr_schedule="cosine", warmup_updates=10, min_lr_ratio=0.1,
        )
        fn = sched.lr_lambda if not isinstance(sched.lr_lambda, list) else sched.lr_lambda[0]
        self.assertAlmostEqual(fn(0), 0.1)
        self.assertAlmostEqual(fn(9), 1.0)
        self.assertAlmostEqual(fn(100), 0.1)

        # Stage-2 curriculum (start_step=1000, total_steps=2000): 12-update warmup to 1.5e-6, cosine floor 5e-7
        sched_p2 = grpo_mod.build_lr_scheduler(
            optimizer=None, total_steps=2000, gradient_accum=8, start_step=1000,
            lr_schedule="cosine", warmup_updates=12, min_lr=5.0e-7, peak_lr=1.5e-6,
        )
        fn_p2 = sched_p2.lr_lambda if not isinstance(sched_p2.lr_lambda, list) else sched_p2.lr_lambda[0]
        self.assertAlmostEqual(fn_p2(0), 1.0 / 12.0)
        self.assertAlmostEqual(fn_p2(11), 1.0)
        self.assertAlmostEqual(fn_p2(125), 5.0e-7 / 1.5e-6)

        # 5. Verify greedy sample_action at temperature=0.0 uses argmax (not multinomial)
        import torch

        class _ToyTokenizer:
            def __call__(self, prompt, return_tensors="pt"):
                return types.SimpleNamespace(to=lambda device: {"input_ids": [1]})
            def encode(self, s, add_special_tokens=False):
                return [int(s)]

        class _ToyModel:
            def __call__(self, **inputs):
                # 9-token vocab where action 3 has the highest logit
                row = torch.tensor([0.1, 0.2, 0.3, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                class _Logits:
                    def __getitem__(self, idx):
                        return row
                return types.SimpleNamespace(logits=_Logits())

        grpo_mod._ACTION_TOKEN_TENSOR = None
        valid_mask = torch.tensor([True] * 9, dtype=torch.bool)
        act_id, tok_id, _ = grpo_mod.sample_action(
            _ToyModel(), _ToyTokenizer(), "prompt", "cpu", valid_mask, temperature=0.0
        )
        self.assertEqual(act_id, 3)
        self.assertEqual(tok_id, 3)

    def test_eval_checkpoints_metrics_and_offline_oracle(self):
        eval_mod = _load_script_module("scripts/06_eval_checkpoints.py", "eval_ckpt_mod")
        self.assertEqual(eval_mod.compute_em("The Paris!", "paris"), 1.0)
        self.assertEqual(eval_mod.compute_em("NYC", ["New York City", "NYC"]), 1.0)
        self.assertAlmostEqual(eval_mod.compute_f1("New York City", "New York"), 0.8)
        self.assertAlmostEqual(eval_mod.compute_f1("NYC", ["New York", "NYC"]), 1.0)
        self.assertTrue(eval_mod.is_abstention("No relevant information found."))
        self.assertFalse(eval_mod.is_abstention("Paris"))

        # Verify Offline Optimal (Waterfall Oracle) chooses cheapest correct route per query
        route_cheap = [
            {"q_idx": 0, "label": "Direct SLM", "action_ids": [0], "path_str": "0", "num_steps": 1,
             "is_multi_hop": False, "has_decompose": False, "is_timeout": False,
             "is_correct": True, "em": 1.0, "f1": 1.0, "joules": 50.0, "latency_sec": 0.5},
            {"q_idx": 1, "label": "Direct SLM", "action_ids": [0], "path_str": "0", "num_steps": 1,
             "is_multi_hop": False, "has_decompose": False, "is_timeout": False,
             "is_correct": False, "em": 0.0, "f1": 0.0, "joules": 50.0, "latency_sec": 0.5},
        ]
        route_heavy = [
            {"q_idx": 0, "label": "Fixed [3->1]", "action_ids": [3, 1], "path_str": "3 -> 1", "num_steps": 2,
             "is_multi_hop": False, "has_decompose": False, "is_timeout": False,
             "is_correct": True, "em": 1.0, "f1": 1.0, "joules": 300.0, "latency_sec": 2.0},
            {"q_idx": 1, "label": "Fixed [3->1]", "action_ids": [3, 1], "path_str": "3 -> 1", "num_steps": 2,
             "is_multi_hop": False, "has_decompose": False, "is_timeout": False,
             "is_correct": True, "em": 1.0, "f1": 1.0, "joules": 300.0, "latency_sec": 2.0},
        ]
        summary, recs = eval_mod.build_offline_oracle_baseline("hotpot", [route_cheap, route_heavy])
        self.assertAlmostEqual(summary["accuracy"], 1.0)
        self.assertAlmostEqual(summary["mean_joules"], 175.0)
        self.assertEqual(recs[0]["oracle_selected_policy"], "Direct SLM")
        self.assertEqual(recs[1]["oracle_selected_policy"], "Fixed [3->1]")

    def test_minimal_three_invariant_action_mask(self):
        from src.agent import actions
        from src.env.state import create_initial_state

        def _as_list(t):
            return t.tolist() if hasattr(t, "tolist") else list(t.data)

        # Step 0: actions 0-7 valid, reserved FAIL (8) masked
        st0 = create_initial_state("Compare A and B")
        m0 = _as_list(actions.get_valid_action_mask(st0, "cpu"))
        self.assertEqual(m0, [True, True, True, True, True, True, True, True, False])

        # Non-decomposed after retrieval: DEC_RSN (7) is allowed (no arbitrary ban)
        st_ret = dict(st0, history=[{"action_id": actions.ACTION_RET_KEY}])
        m_ret = _as_list(actions.get_valid_action_mask(st_ret, "cpu"))
        self.assertTrue(m_ret[actions.ACTION_DEC_RSN])
        self.assertFalse(m_ret[actions.ACTION_FAIL])

        # After reasoning (4/5), escalating or refining reasoning (e.g. 4 -> 5) remains allowed
        st_rsn = dict(st0, history=[{"action_id": actions.ACTION_RSN_SLM}])
        m_rsn = _as_list(actions.get_valid_action_mask(st_rsn, "cpu"))
        self.assertTrue(m_rsn[actions.ACTION_RSN_LLM])
        self.assertTrue(m_rsn[actions.ACTION_RET_VEC])
        self.assertTrue(m_rsn[actions.ACTION_DEC_LLM])

        # Active decomposition plan masks plan-overwrite (6, 7) while allowing retrieval, reasoning, and generation
        st_sq = dict(
            st0,
            subqueries=[{"id": 0, "question": "What is A?", "status": "ACTIVE", "answer": None}],
            history=[{"action_id": actions.ACTION_DEC_LLM}, {"action_id": actions.ACTION_RET_KEY}, {"action_id": actions.ACTION_RSN_SLM}],
        )
        m_sq = _as_list(actions.get_valid_action_mask(st_sq, "cpu"))
        self.assertFalse(m_sq[actions.ACTION_DEC_LLM])
        self.assertFalse(m_sq[actions.ACTION_DEC_RSN])
        self.assertTrue(m_sq[actions.ACTION_RSN_LLM])
        self.assertTrue(m_sq[actions.ACTION_RET_VEC])
        self.assertTrue(m_sq[actions.ACTION_GEN_LLM])

        # Once all subqueries are ANSWERED, reasoning/retrieval remain allowed (only re-decompose 6/7 & FAIL 8 masked)
        st_done = dict(
            st0,
            subqueries=[{"id": 0, "question": "What is A?", "status": "ANSWERED", "answer": "Alpha"}],
            history=[{"action_id": actions.ACTION_GEN_LLM}],
        )
        m_done = _as_list(actions.get_valid_action_mask(st_done, "cpu"))
        self.assertEqual(m_done, [True, True, True, True, True, True, False, False, False])

        # Horizon feasibility: steps_remaining <= 2 disallows DEC (6, 7); steps_remaining <= unanswered + 1 forces [0, 1]
        st_near_end = dict(st0, history=[{"action_id": actions.ACTION_RET_KEY}] * 13)  # 2 steps remaining
        m_near_end = _as_list(actions.get_valid_action_mask(st_near_end, "cpu", max_steps=15))
        self.assertFalse(m_near_end[actions.ACTION_DEC_LLM])
        self.assertFalse(m_near_end[actions.ACTION_DEC_RSN])
        self.assertTrue(m_near_end[actions.ACTION_GEN_LLM])

        st_last = dict(st0, history=[{"action_id": actions.ACTION_RET_KEY}] * 14)  # 1 step remaining
        m_last = _as_list(actions.get_valid_action_mask(st_last, "cpu", max_steps=15))
        self.assertEqual(m_last, [True, True, False, False, False, False, False, False, False])

    def test_append_only_prompt_prefix_and_kv_cache_reuse(self):
        import torch
        from src.agent import actions
        from src.agent.prompts import format_state_for_prompt
        from src.env.state import create_initial_state
        from src.rl.grpo_core import KVCachedRouterSession

        s0 = create_initial_state("Who directed the film starring Actor X?")
        p0 = format_state_for_prompt(s0, max_steps=15) + " Action: "

        s1 = dict(
            s0,
            documents=[{"title": "Doc1", "content": "Full paragraph one with detail.", "relevance": "UNKNOWN"}],
            history=[{
                "action_id": actions.ACTION_RET_KEY,
                "action_name": "RET_KEY",
                "observation": "[Keyword Search] Found 1 docs. Added 1 unique docs to context.",
                "added_docs_count": 1,
            }],
        )
        p1 = format_state_for_prompt(s1, max_steps=15) + " Action: "

        s2 = dict(
            s1,
            history=s1["history"] + [{
                "action_id": actions.ACTION_RSN_SLM,
                "action_name": "RSN_SLM",
                "observation": "Generated plan: search director of Film Y.",
                "added_docs_count": 0,
            }],
        )
        p2 = format_state_for_prompt(s2, max_steps=15) + " Action: "

        # Strict prefix invariant across every step and full lossless document content
        self.assertTrue(p1.startswith(p0))
        self.assertTrue(p2.startswith(p1))
        self.assertIn("Full paragraph one with detail.", p1)
        self.assertEqual(p2.count("Full paragraph one with detail."), 1)  # emitted once, never duplicated

        # Verify KVCachedRouterSession reuses prefix cache and passes only delta tokens on Step 1+
        seen_lens = []

        class _CharTokenizer:
            def __call__(self, text, return_tensors="pt"):
                return {"input_ids": [[ord(c) for c in text]]}

        class _DummyCacheModel:
            def __call__(self, input_ids, attention_mask=None, past_key_values=None, use_cache=True, logits_to_keep=1):
                raw = input_ids.tolist() if hasattr(input_ids, "tolist") else input_ids.data
                seq_len = len(raw[0]) if raw and isinstance(raw[0], list) else len(raw)
                seen_lens.append((seq_len, past_key_values is not None))
                row = torch.tensor([0.1] * 9)
                class _Logits:
                    def __getitem__(self, idx):
                        return row
                return types.SimpleNamespace(logits=_Logits(), past_key_values=("cached_kv",))

        sess = KVCachedRouterSession(_DummyCacheModel(), _CharTokenizer(), "cpu", use_kv_cache=True)
        sess.forward_last_logits(p0)
        sess.forward_last_logits(p1)
        sess.forward_last_logits(p2)

        self.assertEqual(sess.cache_misses, 1)
        self.assertEqual(sess.cache_hits, 2)
        self.assertEqual(seen_lens[0], (len(p0), False))
        self.assertEqual(seen_lens[1], (len(p1) - len(p0), True))
        self.assertEqual(seen_lens[2], (len(p2) - len(p1), True))

    def test_context_length_aware_offline_energy_scaling(self):
        from src.agent import actions
        from src.env import cost_table

        with tempfile.TemporaryDirectory() as tmp:
            cal_path = os.path.join(tmp, "cost_table.json")
            custom = {
                "datasets": {"hotpot": {"1": 200.0, "2": 50.0, "3": 150.0}},
                "default": {"1": 200.0, "2": 50.0, "3": 150.0},
                "router_decision": 16.0,
            }
            with open(cal_path, "w", encoding="utf-8") as f:
                json.dump(custom, f)
            cost_table._CACHE["mtime"] = None
            cost_table.reload_cost_table(cal_path)

            # Worker scaling: flat at <=5 docs, scales upward above 5 docs
            j_base = cost_table.get_offline_step_joules("hotpot", actions.ACTION_GEN_LLM, cal_path, num_docs=5)
            j_20 = cost_table.get_offline_step_joules("hotpot", actions.ACTION_GEN_LLM, cal_path, num_docs=20)
            self.assertAlmostEqual(j_base, 200.0)
            self.assertGreater(j_20, j_base)

            # Router scaling: KV-cached reasoning step (0 new docs) is much cheaper than uncached re-prefill
            r_step0 = cost_table.get_router_decision_joules(cal_path, new_docs=0, total_docs=0, step_i=0, kv_cached=True)
            r_cached_rsn = cost_table.get_router_decision_joules(cal_path, new_docs=0, total_docs=10, step_i=2, kv_cached=True)
            r_uncached_rsn = cost_table.get_router_decision_joules(cal_path, new_docs=0, total_docs=10, step_i=2, kv_cached=False)
            self.assertAlmostEqual(r_step0, 16.0)
            self.assertLess(r_cached_rsn, r_uncached_rsn)

    def test_tier1_decompose_bridge_handoff_doc_scoping_and_kv_cues(self):
        from src.agent import actions, workers
        from src.agent.prompts import format_state_for_prompt
        from src.env.engine import GreenEngine
        from src.env.state import create_initial_state

        captured_prompts = []

        class _FakeWorker:
            def __init__(self, responses):
                self._responses = list(responses)

            def generate(self, prompt: str, system: str = "") -> str:
                captured_prompts.append(prompt)
                return self._responses.pop(0) if self._responses else "ok"

        class _FakeRetriever:
            def search_bm25(self, q, k=5):
                return [f"BM25_{q}: Content for {q}"]

            def search_dense(self, q, k=5):
                return [f"Dense_{q}: Content for {q}"]

        orig_llm = workers.llm_worker
        orig_slm = workers.slm_worker
        try:
            # 1. Verify engine caps subqueries to 3, tags docs with subquery_id, and records monotonic cues
            workers.llm_worker = _FakeWorker([
                "1. Who directed Inception?\n2. What nationality is #1?\n3. Extra Q3?\n4. Extra Q4?",  # DEC_LLM
                "Inception director",                    # RET_VEC subq 0
                "Christopher Nolan",                     # GEN_LLM subq 0
                "Christopher Nolan nationality",         # RET_VEC subq 1
                "No relevant information found.",        # GEN_LLM subq 1 (refusal)
                "Extra Q3 search",                       # RET_VEC subq 2
                "British-American",                      # GEN_LLM subq 2
                "British-American",                      # GEN_LLM final
            ])
            workers.slm_worker = _FakeWorker(["kw search"])

            eng = GreenEngine(retriever=_FakeRetriever(), offline_energy=True)
            s = create_initial_state("What nationality is the director of Inception?", dataset="hotpot")
            prompts_seq = [format_state_for_prompt(s, max_steps=15) + " Action: "]

            # Step 1: Decompose -> capped at 3 subqueries, sequential IDs 0,1,2
            s = eng.step(s, actions.ACTION_DEC_LLM)
            self.assertEqual(len(s["subqueries"]), 3)
            self.assertEqual([sq["id"] for sq in s["subqueries"]], [0, 1, 2])
            self.assertIn("Sub-task 1/3: Who directed Inception?", s["history"][-1]["step_subtask_cue"])
            prompts_seq.append(format_state_for_prompt(s, max_steps=15) + " Action: ")
            self.assertIn("[Step 2/15 | Docs: 0 | Sub-task 1/3: Who directed Inception?]", prompts_seq[-1])

            # Step 2: Dense search for subq 0 -> tagged subquery_id=0
            s = eng.step(s, actions.ACTION_RET_VEC)
            self.assertEqual(s["documents"][-1]["subquery_id"], 0)
            prompts_seq.append(format_state_for_prompt(s, max_steps=15) + " Action: ")
            self.assertIn("[Step 3/15 | Docs: 1 | Sub-task 1/3: Who directed Inception?]", prompts_seq[-1])

            # Step 3: Answer subq 0 -> advances to Sub-task 2/3
            s = eng.step(s, actions.ACTION_GEN_LLM)
            self.assertEqual(s["subqueries"][0]["answer"], "Christopher Nolan")
            prompts_seq.append(format_state_for_prompt(s, max_steps=15) + " Action: ")
            self.assertIn("[Step 4/15 | Docs: 1 | Sub-task 2/3: What nationality is #1?]", prompts_seq[-1])

            # Step 4: Dense search for subq 1 -> prompt MUST include resolved #1 -> Christopher Nolan!
            s = eng.step(s, actions.ACTION_RET_VEC)
            vec_prompt_sub1 = captured_prompts[-1]
            self.assertIn("Resolved Sub-Tasks", vec_prompt_sub1)
            self.assertIn("Christopher Nolan", vec_prompt_sub1)
            self.assertEqual(s["documents"][-1]["subquery_id"], 1)
            prompts_seq.append(format_state_for_prompt(s, max_steps=15) + " Action: ")

            # Step 5: Answer subq 1 with refusal -> subq 1 extraction prompt must scope to subq 1's doc (not subq 0's doc!)
            s = eng.step(s, actions.ACTION_GEN_LLM)
            ans_prompt_sub1 = captured_prompts[-1]
            self.assertIn("Dense_Christopher Nolan nationality", ans_prompt_sub1)
            self.assertNotIn("Dense_Inception director", ans_prompt_sub1)
            prompts_seq.append(format_state_for_prompt(s, max_steps=15) + " Action: ")

            # Step 6: Keyword search check on subq 2 -> resolved #1 present, refusal from #2 filtered out!
            kw_q, _ = workers.generate_query_for_keyword_search(s, use_llm=False)
            self.assertEqual(kw_q, "kw search")
            kw_prompt_sub2 = captured_prompts[-1]
            self.assertIn("Christopher Nolan", kw_prompt_sub2)
            self.assertNotIn("No relevant information found", kw_prompt_sub2)

            # Finish subq 2 and check final synthesis prompt sees ALL docs and filters refusal
            s = eng.step(s, actions.ACTION_RET_VEC)
            s = eng.step(s, actions.ACTION_GEN_LLM)
            prompts_seq.append(format_state_for_prompt(s, max_steps=15) + " Action: ")
            self.assertIn("Sub-tasks: 3/3 done", prompts_seq[-1])

            s = eng.step(s, actions.ACTION_GEN_LLM)
            final_prompt = captured_prompts[-1]
            self.assertIn("Dense_Inception director", final_prompt)
            self.assertIn("Dense_Christopher Nolan nationality", final_prompt)
            self.assertIn("Christopher Nolan", final_prompt)
            self.assertNotIn("No relevant information found", final_prompt)

            # Strict prefix invariant must hold across EVERY single step of the decomposed episode!
            for idx in range(1, len(prompts_seq)):
                self.assertTrue(
                    prompts_seq[idx].startswith(prompts_seq[idx - 1]),
                    f"Prefix invariant broken between step {idx - 1} and {idx}",
                )
        finally:
            workers.llm_worker = orig_llm
            workers.slm_worker = orig_slm

    def test_dapo_clip_higher_entropy_bonus_and_kl_free_ref_skip(self):
        import torch
        from src.rl import grpo_core

        # Skip cleanly if running under lightweight torch stub without autograd
        if not hasattr(torch, "tensor") or not hasattr(torch.tensor([1.0]), "backward"):
            return

        class _FakeTok:
            def __call__(self, prompt, return_tensors="pt"):
                return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

            def encode(self, s, add_special_tokens=False):
                return [int(s)] if s.isdigit() else [0]

        adapters_used = []
        param_logits = torch.zeros(9, dtype=torch.float32, requires_grad=True)

        class _DummyLM:
            def set_adapter(self, name):
                adapters_used.append(name)

            def train(self):
                pass

            def eval(self):
                pass

            def __call__(self, **kwargs):
                return types.SimpleNamespace(logits=param_logits.view(1, 1, 9))

        valid_mask = torch.tensor([True, True, True, True, True, True, True, True, False], dtype=torch.bool)
        trajs = [
            [{"step_i": 0, "action_id": 2, "prompt": "p", "old_logprob": torch.tensor(-2.4), "valid_mask": valid_mask, "step_joules": 50.0}],
            [{"step_i": 0, "action_id": 0, "prompt": "p", "old_logprob": torch.tensor(-2.0), "valid_mask": valid_mask, "step_joules": 50.0}],
        ]
        rewards = [0.95, -0.10]
        correct_flags = [True, False]

        # 1. KL-free (kl_coef=0.0) MUST skip reference adapter forward pass and compute finite entropy
        orig_cache = grpo_core._ACTION_TOKEN_TENSOR
        grpo_core._ACTION_TOKEN_TENSOR = None
        try:
            metrics_out = {}
            loss_no_ent, kl_zero, had_bwd = grpo_core.grpo_loss(
                _DummyLM(), _FakeTok(), trajs, rewards, correct_flags,
                joule_lambda=1e-4, device=torch.device("cpu"),
                kl_coef=0.0, clip_eps=0.2, clip_eps_high=0.28, ent_coef=0.0,
                no_force_trajectory=True, reference_mode="adapter",
                metrics_out=metrics_out,
            )
            self.assertTrue(had_bwd)
            self.assertEqual(kl_zero, 0.0)
            self.assertNotIn("reference", adapters_used)
            self.assertGreater(metrics_out["entropy"], 1.9)  # uniform over 8 actions -> ln(8) ≈ 2.079

            # 2. Positive ent_coef must reduce total loss (since loss adds -ent_coef * entropy)
            param_logits.grad = None
            metrics_ent = {}
            loss_with_ent, _, _ = grpo_core.grpo_loss(
                _DummyLM(), _FakeTok(), trajs, rewards, correct_flags,
                joule_lambda=1e-4, device=torch.device("cpu"),
                kl_coef=0.0, clip_eps=0.2, clip_eps_high=0.28, ent_coef=0.05,
                no_force_trajectory=True, reference_mode="adapter",
                metrics_out=metrics_ent,
            )
            self.assertLess(loss_with_ent, loss_no_ent)
        finally:
            grpo_core._ACTION_TOKEN_TENSOR = orig_cache

    def test_per_backbone_cost_table_and_router_only_calibration(self):
        from src.env import cost_table
        from src.oracle.calibrator import EnergyCalibrator

        with tempfile.TemporaryDirectory() as tmp:
            base_path = os.path.join(tmp, "cost_base.json")
            out_path = os.path.join(tmp, "cost_0.5b.json")
            base_payload = {
                "datasets": {"hotpot": {"0": 48.0, "1": 152.0, "2": 47.0}},
                "default": {"0": 60.0, "1": 190.0, "2": 49.0},
                "router_decision": 16.0,
                "telemetry": {"hotpot": {"0": {"mean_joules": 48.0}}, "router_decision": {"mean_joules": 16.0}},
            }
            with open(base_path, "w", encoding="utf-8") as f:
                json.dump(base_payload, f)

            # Verify --router-only copies worker costs and updates router_decision & director_model
            cal = EnergyCalibrator(
                output_path=out_path,
                use_ephemeral=True,
                director_model="Qwen/Qwen2.5-0.5B-Instruct",
                router_only=True,
                base_cost_table=base_path,
            )

            class _NoOpTracker:
                def stop(self):
                    return 0.0

            with mock.patch.object(cal, "_start_tracker", return_value=_NoOpTracker()):
                payload = cal.run()

            self.assertEqual(payload["datasets"]["hotpot"]["1"], 152.0)
            self.assertEqual(payload["metadata"]["director_model"], "Qwen/Qwen2.5-0.5B-Instruct")
            self.assertTrue(os.path.isfile(out_path))

            # Verify COST_TABLE_PATH env override switches active cost table dynamically
            payload["router_decision"] = 3.5
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)

            orig_env = os.environ.get("COST_TABLE_PATH")
            try:
                os.environ["COST_TABLE_PATH"] = out_path
                cost_table._CACHE["mtime"] = None
                self.assertAlmostEqual(cost_table.get_router_decision_joules(step_i=0), 3.5)
            finally:
                if orig_env is None:
                    os.environ.pop("COST_TABLE_PATH", None)
                else:
                    os.environ["COST_TABLE_PATH"] = orig_env
                cost_table._CACHE["mtime"] = None

        # Verify new CLI flags parse cleanly in 05_train_grpo.py and 06_eval_checkpoints.py
        for script_rel in ("scripts/01c_calibrate.py", "scripts/05_train_grpo.py", "scripts/06_eval_checkpoints.py"):
            ast.parse((REPO_ROOT / script_rel).read_text(encoding="utf-8"))

    def test_ucb_tool_signature_and_smdp_pbrs_intrinsic_rewards(self):
        import math
        from src.rl import grpo_core

        # 1. Deduplicated tool signature collapses retrieval spam and caps long loops
        spam_traj = [{"action_id": 2}] * 10 + [{"action_id": 1}]
        clean_traj = [{"action_id": 2}, {"action_id": 1}]
        self.assertEqual(grpo_core.canonical_tool_signature(spam_traj), (2, 1))
        self.assertEqual(
            grpo_core.canonical_tool_signature(spam_traj),
            grpo_core.canonical_tool_signature(clean_traj),
        )
        long_osc = [{"action_id": 2}] + [{"action_id": 4}, {"action_id": 3}] * 7
        self.assertEqual(len(grpo_core.canonical_tool_signature(long_osc)), 6)

        # 2. ToolSignatureUCB boosts rare tools, zeroes timeouts, and anneals to 0
        ucb = grpo_core.ToolSignatureUCB(window=64)
        t_common = [{"action_id": 2}, {"action_id": 1}]
        t_rare = [{"action_id": 2}, {"action_id": 6}, {"action_id": 3}, {"action_id": 1}]
        t_to = [{"action_id": 2}, {"action_id": 3}]
        b0 = ucb.score_and_record_group(
            [t_common, t_common, t_rare, t_to],
            rewards=[-0.10, -0.10, -0.10, -0.25],
            correct_flags=[False, False, False, False],
            step=0,
            ucb_coef=0.04,
            anneal_steps=1500,
        )
        self.assertGreater(b0[2], b0[0])  # rare (2,6,3,1) > repeated (2,1)
        self.assertEqual(b0[3], 0.0)      # timeout gets 0 novelty bonus
        b_done = ucb.score_and_record_group(
            [t_rare], rewards=[-0.10], correct_flags=[False],
            step=1500, ucb_coef=0.04, anneal_steps=1500,
        )
        self.assertEqual(b_done, [0.0])

        # 3. Evidence potential matches whole-word normalized GT and skips yes/no
        st_hit = {"documents": [{"title": "France", "content": "The capital of France is Paris."}]}
        st_no_false = {"documents": [{"title": "Bio", "content": "He is known for cinema."}]}
        self.assertEqual(grpo_core.compute_evidence_potential(st_hit, ["Paris", "Paris, France"]), 1.0)
        self.assertEqual(grpo_core.compute_evidence_potential(st_no_false, "no"), 0.0)
        self.assertEqual(grpo_core.compute_evidence_potential(st_no_false, "known"), 1.0)
        self.assertEqual(grpo_core.compute_evidence_potential(st_no_false, "know"), 0.0)

        # 4. SMDP PBRS preserves parametric [0] > [2->1] energy order when both succeed
        lam = 2.5e-4
        r_direct = grpo_core.compute_causal_returns(
            [{"step_joules": 40.0, "evidence_phi": 0.0}],
            root_reward=math.exp(-lam * 40.0), is_correct=True, joule_lambda=lam,
            pbrs_coef=0.08, final_evidence_phi=0.0,
        )
        r_ret = grpo_core.compute_causal_returns(
            [{"step_joules": 50.0, "evidence_phi": 0.0}, {"step_joules": 200.0, "evidence_phi": 1.0}],
            root_reward=math.exp(-lam * 250.0), is_correct=True, joule_lambda=lam,
            pbrs_coef=0.08, final_evidence_phi=1.0,
        )
        self.assertGreater(r_direct[0], r_ret[0])

        # 5. PBRS rewards uncovering evidence on a missed extraction and penalizes post-evidence bloat
        r_fail_found = grpo_core.compute_causal_returns(
            [{"step_joules": 50.0, "evidence_phi": 0.0}, {"step_joules": 200.0, "evidence_phi": 1.0}],
            root_reward=-0.10, is_correct=False, joule_lambda=lam,
            pbrs_coef=0.08, final_evidence_phi=1.0,
        )
        r_fail_miss = grpo_core.compute_causal_returns(
            [{"step_joules": 50.0, "evidence_phi": 0.0}, {"step_joules": 200.0, "evidence_phi": 0.0}],
            root_reward=-0.10, is_correct=False, joule_lambda=lam,
            pbrs_coef=0.08, final_evidence_phi=0.0,
        )
        self.assertGreater(r_fail_found[0], r_fail_miss[0])  # Step 0 gets +beta*exp(-lam*J) for finding doc
        self.assertLess(r_fail_found[1], -0.10)              # Once doc already in context (phi=1), extra spend < 0

        # 6. All-failed group with a timeout: zero-intrinsic fail never gets positive adv from timeout peer,
        #    while genuine PBRS discovery gets bounded positive advantage
        trajs_af = [
            [{"step_joules": 50.0, "evidence_phi": 0.0}, {"step_joules": 200.0, "evidence_phi": 1.0}],  # found doc
            [{"step_joules": 50.0, "evidence_phi": 0.0}, {"step_joules": 200.0, "evidence_phi": 0.0}],  # plain fail
            [{"step_joules": 50.0, "evidence_phi": 0.0}, {"step_joules": 200.0, "evidence_phi": 0.0}],  # timeout
        ]
        advs, all_ok = grpo_core.compute_step_advantages(
            trajectories=trajs_af,
            rewards=[-0.10, -0.10, -0.25],
            correct_flags=[False, False, False],
            joule_lambda=lam,
            no_force_trajectory=True,
            pbrs_coef=0.08,
            final_evidence_phis=[1.0, 0.0, 0.0],
        )
        self.assertFalse(all_ok)
        self.assertGreater(advs[0][0], 0.0)   # evidence discovery rewarded
        self.assertLessEqual(advs[1][0], 0.0) # plain fail does NOT profit from sibling timeout
        self.assertLess(advs[2][0], 0.0)      # timeout strictly penalized

    def test_step_cost_proxy_rl_baseline(self):
        import ast
        import math
        from src.rl import grpo_core

        lam = 2.5e-4
        proxy = 150.0
        st_cheap = {"answer": "Paris", "status": "SOLVED", "total_joules": 100.0, "history": [{}, {}]}
        st_heavy = {"answer": "Paris", "status": "SOLVED", "total_joules": 450.0, "history": [{}, {}]}

        # Physical Joules: cheap 2-step strictly beats heavy 2-step
        r_cheap_phys, ok1 = grpo_core.compute_reward(st_cheap, "Paris", "Capital of France?", True, lam)
        r_heavy_phys, ok2 = grpo_core.compute_reward(st_heavy, "Paris", "Capital of France?", True, lam)
        self.assertTrue(ok1 and ok2)
        self.assertGreater(r_cheap_phys, r_heavy_phys)

        # Step-count proxy: identical hop count => identical reward regardless of hardware Joules
        r_cheap_prox, _ = grpo_core.compute_reward(
            st_cheap, "Paris", "Capital of France?", True, lam, step_cost_proxy=proxy, num_steps=2
        )
        r_heavy_prox, _ = grpo_core.compute_reward(
            st_heavy, "Paris", "Capital of France?", True, lam, step_cost_proxy=proxy, num_steps=2
        )
        self.assertAlmostEqual(r_cheap_prox, math.exp(-lam * proxy * 2), places=9)
        self.assertAlmostEqual(r_cheap_prox, r_heavy_prox, places=9)

        # Shorter hop count still strictly beats longer hop count under proxy
        r_4step_prox, _ = grpo_core.compute_reward(
            st_cheap, "Paris", "Capital of France?", True, lam, step_cost_proxy=proxy, num_steps=4
        )
        self.assertGreater(r_cheap_prox, r_4step_prox)

        # Causal return-to-go under proxy ignores per-step physical Joule differences
        t_cheap = [{"step_joules": 40.0, "evidence_phi": 0.0}, {"step_joules": 60.0, "evidence_phi": 1.0}]
        t_heavy = [{"step_joules": 180.0, "evidence_phi": 0.0}, {"step_joules": 270.0, "evidence_phi": 1.0}]
        g_cheap = grpo_core.compute_causal_returns(t_cheap, r_cheap_prox, True, lam, step_cost_proxy=proxy)
        g_heavy = grpo_core.compute_causal_returns(t_heavy, r_heavy_prox, True, lam, step_cost_proxy=proxy)
        self.assertAlmostEqual(g_cheap[0], math.exp(-lam * proxy * 2), places=9)
        self.assertAlmostEqual(g_cheap[1], math.exp(-lam * proxy * 1), places=9)
        self.assertEqual(g_cheap, g_heavy)

        # Equal-length solved pair has zero advantage variance under proxy (returns None)
        adv_prox, _ = grpo_core.compute_step_advantages(
            [t_cheap, t_heavy], [r_cheap_prox, r_heavy_prox], [True, True],
            lam, no_force_trajectory=True, step_cost_proxy=proxy,
        )
        self.assertIsNone(adv_prox)

        # Syntax check for updated training scripts
        for script_rel in ("scripts/05_train_grpo.py", "scripts/05b_train_grpo_zero.py"):
            ast.parse((REPO_ROOT / script_rel).read_text(encoding="utf-8"))

    def test_adaptive_rag_classifier_and_rollout(self):
        import ast
        import contextlib
        import importlib.util
        import types
        import torch
        from src.baselines import adaptive_rag

        # 1. Silver labeling picks cheapest correct tier (0 < 1 < 2), respects prior/drop fallback
        self.assertEqual(adaptive_rag.select_adaptive_tier_label({0: True, 1: True, 2: True}, "hotpot"), 0)
        self.assertEqual(adaptive_rag.select_adaptive_tier_label({0: False, 1: True, 2: True}, "hotpot"), 1)
        self.assertEqual(adaptive_rag.select_adaptive_tier_label({0: False, 1: False, 2: True}, "squad"), 2)
        self.assertEqual(adaptive_rag.select_adaptive_tier_label({0: False, 1: False, 2: False}, "squad", "prior"), 1)
        self.assertEqual(adaptive_rag.select_adaptive_tier_label({0: False, 1: False, 2: False}, "hotpot", "prior"), 2)
        self.assertIsNone(adaptive_rag.select_adaptive_tier_label({0: False, 1: False, 2: False}, "hotpot", "drop"))

        # 2. End-to-end rollout_adaptive_rag tracks router Joules and dispatches predicted tier
        class _DummyBackbone:
            def __call__(self, input_ids, attention_mask=None, use_cache=False):
                # Shape [1, 3, 4] represented via simple nested tensor/list compatible with stub & real torch
                class _FakeHidden:
                    shape = (1, 3, 4)

                    def __getitem__(self, key):
                        return torch.tensor([1.0, 2.0, 3.0, 4.0])

                return types.SimpleNamespace(last_hidden_state=_FakeHidden())

        class _DummyModel:
            def __init__(self):
                self.model = _DummyBackbone()

            def eval(self):
                return self

        class _DummyHead:
            def eval(self):
                return self

            def __call__(self, hidden):
                return torch.tensor([[0.1, 5.0, 0.2]])  # predicts tier 1 (fixed_2_1)

        head = _DummyHead()
        dummy_model = _DummyModel()

        spec = importlib.util.spec_from_file_location("eval06_adapt", REPO_ROOT / "scripts/06_eval_checkpoints.py")
        eval06 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(eval06)

        class _DummyTok:
            def __call__(self, prompt, return_tensors="pt", truncation=True, max_length=512):
                self.last_prompt = prompt
                return types.SimpleNamespace(
                    to=lambda dev: {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}
                )

        class _FakeEngine:
            offline_energy = False

            @contextlib.contextmanager
            def track_energy(self, task_name):
                yield {"cost": 9.5}

            def step(self, state, aid):
                st = dict(state)
                st["total_joules"] = float(st.get("total_joules", 0.0)) + 100.0
                if aid == 1:
                    st["answer"] = "Paris"
                    st["status"] = "SOLVED"
                return st

        tok = _DummyTok()
        init_st = {"question": "What is the capital of France?", "answer": "Paris", "dataset": "squad", "total_joules": 0.0}
        aids, fin, ok = eval06.rollout_adaptive_rag(
            dummy_model, head, tok, _FakeEngine(), init_st, torch.device("cpu")
        )
        self.assertTrue(ok)
        self.assertIn("What is the capital of France?", tok.last_prompt)
        self.assertNotIn("squad", tok.last_prompt.lower())  # strictly query-only, no dataset leak
        self.assertEqual(aids, [2, 1])  # tier 1 -> fixed_2_1
        self.assertEqual(fin["adaptive_tier"], 1)
        self.assertAlmostEqual(fin["router_joules"], 9.5, places=6)
        self.assertAlmostEqual(fin["total_joules"], 209.5, places=6)

        ast.parse((REPO_ROOT / "scripts/05c_train_adaptive_rag.py").read_text(encoding="utf-8"))

    def test_crag_cascade_and_ircot_abstention_baseline(self):
        import contextlib
        import importlib.util
        from unittest import mock
        from src.agent import workers

        # 1. CRAG grade parser handles INCORRECT vs CORRECT cleanly
        self.assertEqual(workers.parse_crag_grade("INCORRECT"), "INCORRECT")
        self.assertEqual(workers.parse_crag_grade("Verdict: incorrect — missing bridge entity"), "INCORRECT")
        self.assertEqual(workers.parse_crag_grade("CORRECT"), "CORRECT")
        self.assertEqual(workers.parse_crag_grade("ambiguous."), "AMBIGUOUS")
        self.assertEqual(workers.parse_crag_grade(""), "AMBIGUOUS")

        spec = importlib.util.spec_from_file_location("eval06_crag", REPO_ROOT / "scripts/06_eval_checkpoints.py")
        eval06 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(eval06)

        class _FakeCragEngine:
            offline_energy = False

            def __init__(self, first_answer="Paris"):
                self.first_answer = first_answer
                self.gen_calls = 0

            @contextlib.contextmanager
            def track_energy(self, task_name):
                yield {"cost": 45.0}

            def step(self, state, aid):
                st = dict(state)
                st["total_joules"] = float(st.get("total_joules", 0.0)) + 100.0
                if aid == 2:
                    st["documents"] = [{"title": "Doc1", "content": "Evidence"}]
                elif aid == 1:
                    self.gen_calls += 1
                    st["answer"] = self.first_answer if self.gen_calls == 1 else "Recovered Answer"
                    st["status"] = "SOLVED"
                return st

        init_st = {"question": "Q?", "answer": "Paris", "dataset": "hotpot", "total_joules": 0.0, "documents": []}

        # CORRECT + confident answer -> [2, 1]
        with mock.patch.object(eval06, "grade_retrieval_sufficiency", return_value=("CORRECT", "CORRECT")):
            aids, fin, ok = eval06.rollout_crag_cascade(_FakeCragEngine("Paris"), init_st)
        self.assertTrue(ok)
        self.assertEqual(aids, [2, 1])
        self.assertAlmostEqual(fin["router_joules"], 45.0, places=6)
        self.assertAlmostEqual(fin["total_joules"], 245.0, places=6)

        # CORRECT + abstention fallback -> [2, 1, 4, 3, 1]
        with mock.patch.object(eval06, "grade_retrieval_sufficiency", return_value=("CORRECT", "CORRECT")):
            aids, fin, ok = eval06.rollout_crag_cascade(_FakeCragEngine("Not provided in context"), init_st)
        self.assertEqual(aids, [2, 1, 4, 3, 1])
        self.assertEqual(fin["answer"], "Recovered Answer")

        # AMBIGUOUS -> [2, 3, 1]
        with mock.patch.object(eval06, "grade_retrieval_sufficiency", return_value=("AMBIGUOUS", "AMBIGUOUS")):
            aids, fin, ok = eval06.rollout_crag_cascade(_FakeCragEngine("Paris"), init_st)
        self.assertEqual(aids, [2, 3, 1])

        # INCORRECT -> [2, 4, 3, 1]
        with mock.patch.object(eval06, "grade_retrieval_sufficiency", return_value=("INCORRECT", "INCORRECT")):
            aids, fin, ok = eval06.rollout_crag_cascade(_FakeCragEngine("Paris"), init_st)
        self.assertEqual(aids, [2, 4, 3, 1])

        # Zero-overhead [2->1] -> IRCoT abstention cascade synthesis
        rec_21 = [
            {
                "q_idx": 0, "dataset": "hotpot", "label": "Fixed [2 -> 1]", "question": "Q?",
                "ground_truth": "A", "prediction": "Insufficient information", "action_ids": [2, 1],
                "path_str": "2 -> 1", "num_steps": 2, "is_multi_hop": False, "has_decompose": False,
                "is_timeout": False, "is_correct": False, "em": 0.0, "f1": 0.0,
                "joules": 200.0, "latency_sec": 1.0, "power_watts": 200.0,
            }
        ]
        rec_ircot = [
            {
                "q_idx": 0, "dataset": "hotpot", "label": "IRCoT", "question": "Q?",
                "ground_truth": "A", "prediction": "A", "action_ids": [2, 4, 3, 1],
                "path_str": "2 -> 4 -> 3 -> 1", "num_steps": 4, "is_multi_hop": True, "has_decompose": False,
                "is_timeout": False, "is_correct": True, "em": 1.0, "f1": 1.0,
                "joules": 600.0, "latency_sec": 3.0, "power_watts": 200.0,
            }
        ]
        summ, recs = eval06.build_abstention_cascade_baseline("hotpot", rec_21, rec_ircot, escalation_name="IRCoT")
        self.assertEqual(summ["label"], "Heuristic Cascade ([2->1] -> IRCoT)")
        self.assertTrue(recs[0]["is_correct"])
        self.assertFalse(recs[0]["has_decompose"])
        self.assertAlmostEqual(recs[0]["joules"], 800.0, places=6)

    def test_supervised_crag_evaluator_and_threshold_calibration(self):
        import ast
        import contextlib
        import importlib.util
        import types
        from unittest import mock
        import torch
        from src.baselines import crag_evaluator

        # 1. Threshold mapping into CORRECT / AMBIGUOUS / INCORRECT
        self.assertEqual(crag_evaluator.score_to_crag_grade(0.80, 0.35, 0.65), "CORRECT")
        self.assertEqual(crag_evaluator.score_to_crag_grade(0.50, 0.35, 0.65), "AMBIGUOUS")
        self.assertEqual(crag_evaluator.score_to_crag_grade(0.20, 0.35, 0.65), "INCORRECT")

        # 2. Leak-free dev-fold SMDP threshold calibration recovers clean separation
        probs = [0.90, 0.85, 0.50, 0.45, 0.15, 0.10]
        ok_21 = [True, True, False, False, False, False]
        ok_231 = [True, True, True, True, False, False]
        ok_ircot = [True, True, True, True, True, True]
        tl, th, best_er = crag_evaluator.calibrate_crag_thresholds(
            probs, ok_21, ok_231, ok_ircot, joule_lambda=2.5e-4
        )
        self.assertGreater(th, tl)
        self.assertLessEqual(tl, 0.45)
        self.assertGreater(tl, 0.15)
        self.assertLessEqual(th, 0.85)
        self.assertGreater(th, 0.50)
        self.assertGreater(best_er, 0.80)

        # 3. End-to-end rollout_supervised_crag_cascade tracks evaluator Joules & branches cleanly
        spec = importlib.util.spec_from_file_location("eval06_scrag", REPO_ROOT / "scripts/06_eval_checkpoints.py")
        eval06 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(eval06)

        class _DummyEvalEngine:
            offline_energy = False

            def __init__(self, first_ans="Paris"):
                self.first_ans = first_ans
                self.calls = 0

            @contextlib.contextmanager
            def track_energy(self, task_name):
                yield {"cost": 14.2}

            def step(self, state, aid):
                st = dict(state)
                st["total_joules"] = float(st.get("total_joules", 0.0)) + 100.0
                if aid == 2:
                    st["documents"] = [{"title": "France", "content": "Paris is the capital of France."}]
                elif aid == 1:
                    self.calls += 1
                    st["answer"] = self.first_ans if self.calls == 1 else "Recovered"
                    st["status"] = "SOLVED"
                return st

        dummy_m = types.SimpleNamespace(eval=lambda: None)
        dummy_h = types.SimpleNamespace(eval=lambda: None)
        init_st = {"question": "Capital of France?", "answer": "Paris", "dataset": "squad", "total_joules": 0.0, "documents": []}

        with mock.patch.object(eval06, "predict_crag_sufficiency", return_value=("CORRECT", 0.91)):
            aids, fin, ok = eval06.rollout_supervised_crag_cascade(
                dummy_m, dummy_h, None, _DummyEvalEngine("Paris"), init_st, torch.device("cpu")
            )
        self.assertTrue(ok)
        self.assertEqual(aids, [2, 1])
        self.assertAlmostEqual(fin["router_joules"], 14.2, places=6)
        self.assertAlmostEqual(fin["total_joules"], 214.2, places=6)
        self.assertAlmostEqual(fin["crag_prob"], 0.91, places=6)

        with mock.patch.object(eval06, "predict_crag_sufficiency", return_value=("AMBIGUOUS", 0.50)):
            aids, fin, ok = eval06.rollout_supervised_crag_cascade(
                dummy_m, dummy_h, None, _DummyEvalEngine("Paris"), init_st, torch.device("cpu")
            )
        self.assertEqual(aids, [2, 3, 1])

        with mock.patch.object(eval06, "predict_crag_sufficiency", return_value=("INCORRECT", 0.12)):
            aids, fin, ok = eval06.rollout_supervised_crag_cascade(
                dummy_m, dummy_h, None, _DummyEvalEngine("Paris"), init_st, torch.device("cpu")
            )
        self.assertEqual(aids, [2, 4, 3, 1])

        # Hybrid-231 escalation mode skips RSN_SLM (4) on INCORRECT verdicts -> [2, 3, 1]
        with mock.patch.object(eval06, "predict_crag_sufficiency", return_value=("INCORRECT", 0.12)):
            aids_h, fin_h, ok_h = eval06.rollout_supervised_crag_cascade(
                dummy_m, dummy_h, None, _DummyEvalEngine("Paris"), init_st, torch.device("cpu"),
                crag_escalation_mode="hybrid_231",
            )
        self.assertTrue(ok_h)
        self.assertEqual(aids_h, [2, 3, 1])

        # Verify WaterfallOracle includes RL-discovered [2,3,1]/[3,2,1], IRCoT, and lean Decompose
        from src.agent import actions as act_mod
        from src.oracle.search import WaterfallOracle
        self.assertIn([act_mod.ACTION_RET_KEY, act_mod.ACTION_RET_VEC, act_mod.ACTION_GEN_LLM], WaterfallOracle.STRATEGIES)
        self.assertIn([act_mod.ACTION_RET_VEC, act_mod.ACTION_RET_KEY, act_mod.ACTION_GEN_LLM], WaterfallOracle.STRATEGIES)
        self.assertIn([act_mod.ACTION_RET_KEY, act_mod.ACTION_RSN_SLM, act_mod.ACTION_RET_VEC, act_mod.ACTION_GEN_LLM], WaterfallOracle.STRATEGIES)
        self.assertIn([act_mod.ACTION_DEC_LLM, (act_mod.ACTION_RET_VEC, act_mod.ACTION_GEN_LLM), act_mod.ACTION_GEN_LLM], WaterfallOracle.STRATEGIES)
        ast.parse((REPO_ROOT / "scripts/02_generate.py").read_text(encoding="utf-8"))

        # Verify static Fixed [3 -> 2 -> 1] (GRPO-Zero discovered workflow) rollout
        aids_321, fin_321, ok_321 = eval06.rollout_fixed_policy("fixed_3_2_1", _DummyEvalEngine("Paris"), init_st)
        self.assertTrue(ok_321)
        self.assertEqual(aids_321, [3, 2, 1])
        self.assertAlmostEqual(fin_321["total_joules"], 300.0, places=6)

        ast.parse((REPO_ROOT / "scripts/05d_train_crag_evaluator.py").read_text(encoding="utf-8"))
        ast.parse((REPO_ROOT / "scripts/05c_train_adaptive_rag.py").read_text(encoding="utf-8"))

    def test_grpo_zero_v2_decoupled_advantage_and_pbrs_annealing(self):
        import ast
        import math
        from src.rl import grpo_core

        # 1. PBRS linear annealing: constant when anneal_steps=0, linear decay to 0.0 at anneal_steps
        self.assertAlmostEqual(grpo_core.effective_pbrs_coef(1000, 0.08, 0), 0.08, places=9)
        self.assertAlmostEqual(grpo_core.effective_pbrs_coef(0, 0.08, 1500), 0.08, places=9)
        self.assertAlmostEqual(grpo_core.effective_pbrs_coef(750, 0.08, 1500), 0.04, places=9)
        self.assertAlmostEqual(grpo_core.effective_pbrs_coef(1500, 0.08, 1500), 0.0, places=9)
        self.assertAlmostEqual(grpo_core.effective_pbrs_coef(2500, 0.08, 1500), 0.0, places=9)

        lam = 6.0e-4
        # 2. All-passed easy query: [2->1] (250 J) vs [2->3->1] (550 J)
        t_cheap = [{"step_joules": 50.0, "evidence_phi": 0.0}, {"step_joules": 200.0, "evidence_phi": 1.0}]
        t_heavy = [
            {"step_joules": 50.0, "evidence_phi": 0.0},
            {"step_joules": 160.0, "evidence_phi": 0.0},
            {"step_joules": 340.0, "evidence_phi": 1.0},
        ]
        r_cheap = math.exp(-lam * 250.0)
        r_heavy = math.exp(-lam * 550.0)

        adv_scalar, ok_s = grpo_core.compute_step_advantages(
            [t_cheap, t_heavy], [r_cheap, r_heavy], [True, True],
            lam, no_force_trajectory=True, decoupled_advantage=False,
        )
        adv_dec, ok_d = grpo_core.compute_step_advantages(
            [t_cheap, t_heavy], [r_cheap, r_heavy], [True, True],
            lam, no_force_trajectory=True, decoupled_advantage=True,
            eff_adv_weight=0.30, eff_std_floor=0.05,
        )
        self.assertTrue(ok_s and ok_d)
        # Decoupled GDPO lifts early-exit signal cleanly over raw scalar Dr. GRPO
        self.assertGreater(adv_dec[0][0], adv_scalar[0][0] * 2.5)
        self.assertLess(adv_dec[1][0], adv_scalar[1][0] * 2.5)
        # At depth t=1, absorbed cheap rollout (1.0) vs heavy remaining cost strongly penalizes heavy step 1
        self.assertGreater(adv_dec[0][1], 0.0)
        self.assertLess(adv_dec[1][1], 0.0)

        # 3. Noise floor protection: tiny 10 J spread does NOT blow up to +/-eff_adv_weight
        t_n1 = [{"step_joules": 250.0, "evidence_phi": 0.0}]
        t_n2 = [{"step_joules": 260.0, "evidence_phi": 0.0}]
        adv_noise, _ = grpo_core.compute_step_advantages(
            [t_n1, t_n2], [math.exp(-lam * 250.0), math.exp(-lam * 260.0)], [True, True],
            lam, no_force_trajectory=True, decoupled_advantage=True,
            eff_adv_weight=0.30, eff_std_floor=0.05,
        )
        self.assertLess(abs(adv_noise[0][0]), 0.05)

        # 4. Mixed pass/fail: exploratory fail keeps pure Dr. GRPO accuracy penalty (no 1/std explosion, 0 eff term)
        adv_mix, ok_m = grpo_core.compute_step_advantages(
            [t_cheap, t_cheap, t_cheap, t_heavy],
            [r_cheap, r_cheap, r_cheap, -0.10],
            [True, True, True, False],
            lam, no_force_trajectory=True, decoupled_advantage=True,
            eff_adv_weight=0.30, eff_std_floor=0.05,
        )
        self.assertFalse(ok_m)
        # Expected Dr. GRPO accuracy adv for single miss among 3 passes: -0.10 - (3*1.0 - 0.10)/4 = -0.825
        self.assertAlmostEqual(adv_mix[3][0], -0.825, places=6)

        # 5. Syntax verification of updated training and eval scripts
        for script_rel in (
            "src/rl/grpo_core.py",
            "scripts/05_train_grpo.py",
            "scripts/05b_train_grpo_zero.py",
            "scripts/06_eval_checkpoints.py",
        ):
            ast.parse((REPO_ROOT / script_rel).read_text(encoding="utf-8"))

    def test_heterogeneous_dataset_loaders_and_corpus_mapping(self):
        import ast
        from unittest.mock import patch
        from src.data.loader import DATASET_REGISTRY
        from src.data.twowiki import TwoWikiStreamer
        from src.data.musique import MusiqueStreamer
        from src.data.triviaqa import TriviaQAStreamer
        from src.data.popqa import PopQAStreamer
        from src.env.engine import corpus_type_for_dataset
        from src.env.cost_table import normalize_dataset_key

        # 1. Registry & canonical corpus routing
        for ds_name in ("hotpot", "squad", "nq", "triviaqa", "popqa", "twowiki", "musique"):
            self.assertIn(ds_name, DATASET_REGISTRY)
        self.assertEqual(corpus_type_for_dataset("hotpot"), "fullwiki")
        for dpr_ds in ("squad", "nq", "triviaqa", "popqa", "twowiki", "musique", "2WikiMultihopQA", "musique_ans"):
            self.assertEqual(corpus_type_for_dataset(dpr_ds), "squad_wiki")
        self.assertEqual(normalize_dataset_key("2WikiMultihopQA"), "twowiki")
        self.assertEqual(normalize_dataset_key("trivia_qa"), "triviaqa")
        self.assertEqual(normalize_dataset_key("pop_qa"), "popqa")
        self.assertEqual(normalize_dataset_key("musique_ans"), "musique")

        # Tiny mock HF Dataset supporting column_names, filter, add_column, select, shuffle, len, iter
        class _FakeHFDataset:
            def __init__(self, rows):
                self._rows = [dict(r) for r in rows]

            @property
            def column_names(self):
                return list(self._rows[0].keys()) if self._rows else []

            def __len__(self):
                return len(self._rows)

            def __iter__(self):
                return iter(self._rows)

            def filter(self, fn):
                return _FakeHFDataset([r for r in self._rows if fn(r)])

            def add_column(self, name, vals):
                new_rows = []
                for r, v in zip(self._rows, vals):
                    nr = dict(r)
                    nr[name] = v
                    new_rows.append(nr)
                return _FakeHFDataset(new_rows)

            def select(self, indices):
                return _FakeHFDataset([self._rows[i] for i in indices])

            def shuffle(self, seed=None):
                return _FakeHFDataset(list(reversed(self._rows)))

        # 2. TwoWikiStreamer: fullwiki vs distractor, dict & list schemas
        tw_rows = [
            {
                "id": "tw_1",
                "question": "Who is the mother of the director of Polish-Russian War?",
                "answer": "Małgorzata Braunek",
                "type": "compositional",
                "supporting_facts": {"title": ["Polish-Russian War (film)", "Xawery Żuławski"], "sent_id": [1, 2]},
                "context": {
                    "title": ["Polish-Russian War (film)", "Xawery Żuławski"],
                    "sentences": [["Directed by Xawery Żuławski."], ["His mother is Małgorzata Braunek."]],
                },
            },
            {
                "_id": "tw_2",
                "question": "Compare A and B",
                "answer": "A",
                "type": "comparison",
                "supporting_facts": [["Title A", 0]],
                "context": [["Title A", ["Sentence A."]]],
            },
        ]
        with patch("src.data.twowiki.load_dataset", return_value=_FakeHFDataset(tw_rows)):
            s_fw = TwoWikiStreamer(setting="fullwiki", split="validation")
            items_fw = list(s_fw.stream())
            self.assertEqual(len(items_fw), 2)
            self.assertEqual(items_fw[0]["id"], "tw_1")
            self.assertEqual(items_fw[0]["corpus"], [])
            self.assertEqual(items_fw[0]["gold_titles"], ["Polish-Russian War (film)", "Xawery Żuławski"])
            self.assertEqual(items_fw[0]["question_type"], "compositional")
            self.assertEqual(items_fw[1]["gold_titles"], ["Title A"])

            s_dist = TwoWikiStreamer(setting="distractor", split="validation")
            items_dist = list(s_dist.stream())
            self.assertEqual(len(items_dist[0]["corpus"]), 2)
            self.assertEqual(len(items_dist[1]["corpus"]), 1)

        # 3. MusiqueStreamer: answerable filter, aliases, paragraph_support_idx -> gold_titles, hop_count
        mq_rows = [
            {
                "id": "3hop1__10_20_30",
                "question": "Who is the spouse of the Green performer?",
                "answer": "Miquette Giraudy",
                "answer_aliases": ["M. Giraudy", "Miquette Giraudy"],
                "answerable": True,
                "paragraphs": [
                    {"idx": 0, "title": "Noise Doc", "paragraph_text": "Unrelated."},
                    {"idx": 10, "title": "Green (album)", "paragraph_text": "Performed by Steve Hillage."},
                    {"idx": 14, "title": "Steve Hillage", "paragraph_text": "Partner is Miquette Giraudy."},
                ],
                "question_decomposition": [
                    {"id": 10, "question": "Green >> performer", "answer": "Steve Hillage", "paragraph_support_idx": 10},
                    {"id": 20, "question": "#1 >> spouse", "answer": "Miquette Giraudy", "paragraph_support_idx": 14},
                ],
            },
            {
                "id": "2hop__unans",
                "question": "Unanswerable question?",
                "answer": "",
                "answer_aliases": [],
                "answerable": False,
                "paragraphs": [],
                "question_decomposition": [],
            },
        ]
        with patch("src.data.musique.load_dataset", return_value=_FakeHFDataset(mq_rows)):
            s_mq = MusiqueStreamer(setting="fullwiki", split="validation", answerable_only=True)
            items_mq = list(s_mq.stream())
            self.assertEqual(len(items_mq), 1)
            self.assertEqual(items_mq[0]["answers"], ["Miquette Giraudy", "M. Giraudy"])
            self.assertEqual(items_mq[0]["gold_titles"], ["Green (album)", "Steve Hillage"])
            self.assertEqual(items_mq[0]["hop_count"], 3)
            self.assertEqual(items_mq[0]["corpus"], [])

        # 4. TriviaQAStreamer: nested answer dict aliases + matched_wiki_entity_name
        tqa_rows = [
            {
                "question_id": "tc_2",
                "question": "Who was the man behind The Chipmunks?",
                "answer": {
                    "value": "David Seville",
                    "aliases": ["David Seville", "Ross Bagdasarian"],
                    "normalized_aliases": ["david seville", "ross bagdasarian"],
                    "matched_wiki_entity_name": "Ross Bagdasarian Sr.",
                },
            }
        ]
        with patch("src.data.triviaqa.load_dataset", return_value=_FakeHFDataset(tqa_rows)):
            s_tqa = TriviaQAStreamer(split="validation")
            items_tqa = list(s_tqa.stream())
            self.assertEqual(len(items_tqa), 1)
            self.assertEqual(items_tqa[0]["id"], "tc_2")
            self.assertEqual(items_tqa[0]["answer"], "David Seville")
            self.assertIn("Ross Bagdasarian", items_tqa[0]["answers"])
            self.assertIn("Ross Bagdasarian Sr.", items_tqa[0]["answers"])

        # 5. PopQAStreamer: JSON possible_answers parsing & leak-free disjoint train/validation split
        pop_rows = [
            {
                "id": 100 + i,
                "question": f"What is Entity {i}'s occupation?",
                "obj": "politician",
                "o_aliases": '["statesman"]',
                "possible_answers": '["politician", "political leader"]',
                "s_wiki_title": f"Entity {i}",
                "s_pop": 100 * (i + 1),
                "prop": "occupation",
            }
            for i in range(20)
        ]
        with patch("src.data.popqa.load_dataset", return_value=_FakeHFDataset(pop_rows)):
            s_tr = PopQAStreamer(split="train")
            s_va = PopQAStreamer(split="validation")
            tr_items = list(s_tr.stream())
            va_items = list(s_va.stream())
            self.assertEqual(len(tr_items), 16)
            self.assertEqual(len(va_items), 4)
            self.assertTrue(set(x["id"] for x in tr_items).isdisjoint(set(x["id"] for x in va_items)))
            self.assertEqual(va_items[0]["answers"], ["politician", "political leader", "statesman"])
            self.assertEqual(va_items[0]["s_pop"], 100)
            self.assertEqual(va_items[0]["gold_titles"], ["Entity 0"])

        # 6. Strategy-balanced SFT episode resampling & Adaptive-RAG 5-dataset complexity priors
        import random as _rand
        from src.train.dataset import balance_episodes_by_strategy
        from src.baselines.adaptive_rag import DATASET_COMPLEXITY_PRIOR

        self.assertEqual(DATASET_COMPLEXITY_PRIOR["triviaqa"], 1)
        self.assertEqual(DATASET_COMPLEXITY_PRIOR["popqa"], 1)
        self.assertEqual(DATASET_COMPLEXITY_PRIOR["twowiki"], 2)

        fake_eps = (
            [{"dataset": "triviaqa", "strategy": "[2, 0]", "steps": [{"action_id": 2}, {"action_id": 0}]} for _ in range(100)]
            + [{"dataset": "nq", "strategy": "[2, 0]", "steps": [{"action_id": 2}, {"action_id": 0}]} for _ in range(100)]
            + [{"dataset": "hotpot", "strategy": "[2, 3, 1]", "steps": [{"action_id": 2}, {"action_id": 3}, {"action_id": 1}]} for _ in range(10)]
            + [{"dataset": "twowiki", "strategy": "[2, 4, 3, 1]", "steps": [{"action_id": 2}, {"action_id": 4}, {"action_id": 3}, {"action_id": 1}]} for _ in range(40)]
        )
        bal = balance_episodes_by_strategy(
            fake_eps, max_per_strategy=50, min_per_strategy=40, max_repeat_factor=3, rng=_rand.Random(42)
        )
        by_s = {}
        for ep in bal:
            by_s[ep["strategy"]] = by_s.get(ep["strategy"], 0) + 1
        self.assertEqual(by_s["[2, 0]"], 50)
        # Stratified downsample keeps both triviaqa and nq balanced (25 each)
        ds_20 = [ep["dataset"] for ep in bal if ep["strategy"] == "[2, 0]"]
        self.assertEqual(ds_20.count("triviaqa"), 25)
        self.assertEqual(ds_20.count("nq"), 25)
        # Rare [2, 3, 1] upsampled up to 3x cap (10 -> 30, not 40)
        self.assertEqual(by_s["[2, 3, 1]"], 30)
        self.assertEqual(by_s["[2, 4, 3, 1]"], 40)

        # 7. Syntax checks on modified scripts & loaders
        for rel in (
            "src/data/twowiki.py",
            "src/data/musique.py",
            "src/data/triviaqa.py",
            "src/data/popqa.py",
            "src/data/loader.py",
            "src/train/dataset.py",
            "src/baselines/adaptive_rag.py",
            "scripts/01c_calibrate.py",
            "scripts/03_train_sft.py",
            "scripts/06_eval_checkpoints.py",
        ):
            ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))



if __name__ == "__main__":
    unittest.main()
