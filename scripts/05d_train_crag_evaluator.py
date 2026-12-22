"""
05d_train_crag_evaluator.py — Train Supervised 1.5B CRAG-Style Retrieval-Sufficiency Evaluator

Faithful, steelmanned mid-trajectory CRAG-style baseline on our exact Qwen2.5 + Lucene/FAISS HNSW stack:
  1. Silver Labeling strictly on `train` splits (zero overlap with `validation`):
     Executes Step-1 sparse retrieval [2] RET_KEY and evaluates whether the retrieved passages
     enable [1] GEN_LLM to answer accurately (binary sufficiency target `y in {0, 1}`), plus
     records counterfactual [2 -> 3 -> 1] and [2 -> 4 -> 3 -> 1] outcomes on the internal dev fold
     for leak-free threshold calibration (t_low, t_high) under SMDP reward E[R(2.5e-4)].
  2. Fine-Tuning:
     Trains a `Qwen/Qwen2.5-1.5B-Instruct` LoRA + 2-class linear head (exact backbone parity with
     the Thrifty RAG Director, single-pass ~12-18 J vs. ~52 J for a generative SLM judge).
"""

import argparse
import copy
import json
import logging
import os
import random
import sys
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append(os.getcwd())

from src.agent import actions
from src.baselines.crag_evaluator import (
    calibrate_crag_thresholds,
    create_crag_evaluator_head,
    format_crag_evaluator_prompt,
    forward_crag_logits,
    save_crag_evaluator,
)
from src.data.loader import MixedStreamer
from src.env.state import create_initial_state
from src.oracle.judge import SoftJudge
from src.rl.grpo_core import build_training_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def _exec_steps_from_state(engine, state, action_seq: List[int]) -> str:
    st = copy.deepcopy(state)
    for aid in action_seq:
        try:
            st = engine.step(st, aid)
        except Exception as exc:
            logger.warning("CRAG labeling step %d failed: %s", aid, exc)
            return ""
        if st.get("status") in ("SOLVED", "FAILED"):
            break
    return str(st.get("answer") or "").strip()


def _compute_auroc(labels: List[int], probs: List[float]) -> float:
    pos = [p for y, p in zip(labels, probs) if y == 1]
    neg = [p for y, p in zip(labels, probs) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def generate_crag_labels(
    dataset_list: List[str],
    num_per_dataset: int,
    seed: int,
    labels_jsonl: str,
    profile_counterfactuals: bool = True,
) -> List[Dict[str, Any]]:
    """Generate (or resume) retrieval-sufficiency training examples strictly from `train` splits."""
    existing: List[Dict[str, Any]] = []
    seen_keys = set()
    if os.path.isfile(labels_jsonl):
        with open(labels_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                existing.append(rec)
                seen_keys.add((rec.get("dataset"), rec.get("question")))
        logger.info("Loaded %d existing CRAG evaluator labels from %s", len(existing), labels_jsonl)

    target_total = num_per_dataset * len(dataset_list)
    if len(existing) >= target_total:
        return existing[:target_total]

    if os.path.dirname(labels_jsonl):
        os.makedirs(os.path.dirname(labels_jsonl), exist_ok=True)

    judge = SoftJudge()
    engine = build_training_engine(dataset_list, index_type="hnsw")

    try:
        with open(labels_jsonl, "a", encoding="utf-8") as out_f:
            for ds in dataset_list:
                ds_cfg = {"setting": "fullwiki", "split": "train"} if ds == "hotpot" else {"split": "train"}
                streamer = MixedStreamer(
                    dataset_names=[ds],
                    weights=[1.0],
                    shuffle=True,
                    seed=seed,
                    configs={ds: ds_cfg},
                )
                it = streamer.stream()
                ds_have = sum(1 for r in existing if r.get("dataset") == ds)
                while ds_have < num_per_dataset:
                    try:
                        sample = next(it)
                    except StopIteration:
                        break
                    q = sample["question"]
                    gt = sample["answer"]
                    gold_refs = sample.get("answers") or [gt]
                    if (ds, q) in seen_keys:
                        continue

                    # Step 1: BM25 retrieval once, then branch cleanly from post-BM25 state
                    init_state = create_initial_state(q, gt, dataset=ds)
                    try:
                        post_bm25 = engine.step(init_state, actions.ACTION_RET_KEY)
                    except Exception as exc:
                        logger.warning("BM25 step failed for [%s]: %s", ds, exc)
                        continue

                    docs_compact = [
                        {
                            "title": str(d.get("title", "")) if isinstance(d, dict) else "",
                            "content": (str(d.get("content", "")) if isinstance(d, dict) else str(d))[:500],
                        }
                        for d in (post_bm25.get("documents") or [])[:5]
                    ]

                    pred_21 = _exec_steps_from_state(engine, post_bm25, [actions.ACTION_GEN_LLM])
                    ok_21 = bool(pred_21 and judge.judge(pred_21, gold_refs, q)[0])

                    ok_231 = ok_21
                    ok_ircot = ok_21
                    if profile_counterfactuals and not ok_21:
                        pred_231 = _exec_steps_from_state(
                            engine, post_bm25, [actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM]
                        )
                        ok_231 = bool(pred_231 and judge.judge(pred_231, gold_refs, q)[0])
                        pred_ircot = _exec_steps_from_state(
                            engine, post_bm25, [actions.ACTION_RSN_SLM, actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM]
                        )
                        ok_ircot = bool(pred_ircot and judge.judge(pred_ircot, gold_refs, q)[0])

                    rec = {
                        "dataset": ds,
                        "question": q,
                        "documents": docs_compact,
                        "sufficient": int(ok_21),
                        "ok_2_1": bool(ok_21),
                        "ok_2_3_1": bool(ok_231),
                        "ok_ircot": bool(ok_ircot),
                    }
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    existing.append(rec)
                    seen_keys.add((ds, q))
                    ds_have += 1

                    if ds_have % 25 == 0 or ds_have == num_per_dataset:
                        ds_recs = [r for r in existing if r["dataset"] == ds]
                        pos_rate = 100.0 * sum(r["sufficient"] for r in ds_recs) / max(1, len(ds_recs))
                        logger.info(
                            "[CRAG Labeling | %s] %d/%d | [2->1] Sufficient: %.1f%%",
                            ds, ds_have, num_per_dataset, pos_rate,
                        )
    finally:
        engine.stop()

    return existing


def train_crag_evaluator(
    records: List[Dict[str, Any]],
    base_model_id: str,
    output_dir: str,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 1.0e-4,
    head_lr_mult: float = 5.0,
    val_fraction: float = 0.20,
    joule_lambda: float = 2.5e-4,
    seed: int = 42,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Stratified split on (dataset, sufficient)
    buckets: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for rec in records:
        buckets.setdefault((str(rec.get("dataset", "")), int(rec["sufficient"])), []).append(rec)

    train_data: List[Dict[str, Any]] = []
    val_data: List[Dict[str, Any]] = []
    rng = random.Random(seed)
    for key in sorted(buckets.keys()):
        items = list(buckets[key])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_fraction))) if len(items) >= 4 else 0
        val_data.extend(items[:n_val])
        train_data.extend(items[n_val:])

    label_counts = Counter(int(r["sufficient"]) for r in train_data)
    logger.info(
        "Training Supervised CRAG Evaluator (%s): train=%d, val=%d | train counts=%s",
        base_model_id, len(train_data), len(val_data), dict(sorted(label_counts.items())),
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if not torch.cuda.is_available():
        base_model.to(device)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    evaluator_head = create_crag_evaluator_head(base_model.config.hidden_size, device)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(evaluator_head.parameters())
    optimizer = AdamW(
        [
            {"params": lora_params, "lr": learning_rate, "weight_decay": 0.01},
            {"params": head_params, "lr": learning_rate * head_lr_mult, "weight_decay": 0.01},
        ]
    )

    best_auroc = -1.0
    best_meta: Dict[str, Any] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        evaluator_head.train()
        rng.shuffle(train_data)
        optimizer.zero_grad()

        running_loss = 0.0
        n_batches = 0
        for b_start in range(0, len(train_data), batch_size):
            batch = train_data[b_start : b_start + batch_size]
            prompts = [format_crag_evaluator_prompt(r["question"], r.get("documents", [])) for r in batch]
            targets = torch.tensor([int(r["sufficient"]) for r in batch], dtype=torch.long, device=device)
            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536
            ).to(device)

            logits = forward_crag_logits(model, evaluator_head, inputs)
            loss = F.cross_entropy(logits, targets)
            (loss / max(1, grad_accum)).backward()
            running_loss += float(loss.item())
            n_batches += 1

            if n_batches % grad_accum == 0 or (b_start + batch_size) >= len(train_data):
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

        # Validation + leak-free threshold calibration on internal dev fold
        model.eval()
        evaluator_head.eval()
        val_probs: List[float] = []
        val_labels: List[int] = []
        eval_set = val_data if val_data else train_data[:64]
        with torch.no_grad():
            for b_start in range(0, len(eval_set), batch_size):
                batch = eval_set[b_start : b_start + batch_size]
                prompts = [format_crag_evaluator_prompt(r["question"], r.get("documents", [])) for r in batch]
                inputs = tokenizer(
                    prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536
                ).to(device)
                logits = forward_crag_logits(model, evaluator_head, inputs)
                probs = F.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
                val_probs.extend(float(p) for p in probs)
                val_labels.extend(int(r["sufficient"]) for r in batch)

        val_auroc = _compute_auroc(val_labels, val_probs)
        val_acc_05 = float(np.mean([(p >= 0.5) == bool(y) for p, y in zip(val_probs, val_labels)]))
        t_low, t_high, cal_er = calibrate_crag_thresholds(
            probs=val_probs,
            correct_2_1=[bool(r.get("ok_2_1", r["sufficient"])) for r in eval_set],
            correct_2_3_1=[bool(r.get("ok_2_3_1", r["sufficient"])) for r in eval_set],
            correct_ircot=[bool(r.get("ok_ircot", r["sufficient"])) for r in eval_set],
            joule_lambda=joule_lambda,
        )
        n_corr = sum(1 for p in val_probs if p >= t_high)
        n_amb = sum(1 for p in val_probs if t_low <= p < t_high)
        n_inc = sum(1 for p in val_probs if p < t_low)
        logger.info(
            "Epoch %d/%d | Train Loss: %.4f | Val AUROC: %.4f | Val Acc@0.5: %.4f | "
            "Calibrated (t_low=%.2f, t_high=%.2f) -> E[R]=%.4f | Val splits C/A/I=%d/%d/%d",
            epoch, epochs, running_loss / max(1, n_batches), val_auroc, val_acc_05,
            t_low, t_high, cal_er, n_corr, n_amb, n_inc,
        )

        if val_auroc >= best_auroc:
            best_auroc = val_auroc
            best_meta = {
                "base_model_name_or_path": base_model_id,
                "best_epoch": epoch,
                "train_samples": len(train_data),
                "val_samples": len(val_data),
                "train_label_counts": {str(k): int(v) for k, v in sorted(label_counts.items())},
                "val_auroc": val_auroc,
                "val_acc_at_0_5": val_acc_05,
                "t_low": float(t_low),
                "t_high": float(t_high),
                "calibrated_val_er": float(cal_er),
                "calibration_lambda": float(joule_lambda),
                "val_grade_counts": {"CORRECT": n_corr, "AMBIGUOUS": n_amb, "INCORRECT": n_inc},
            }
            save_crag_evaluator(model, evaluator_head, tokenizer, output_dir, best_meta)
            logger.info("Saved best Supervised CRAG Evaluator to %s (AUROC=%.4f)", output_dir, val_auroc)

    return best_meta


def main():
    parser = argparse.ArgumentParser(description="Train Supervised 1.5B CRAG-Style Retrieval-Sufficiency Evaluator")
    parser.add_argument("--base_model", type=str, default=os.getenv("DIRECTOR_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--datasets", type=str, default="hotpot,squad,nq")
    parser.add_argument("--num_train_per_dataset", type=int, default=500, help="Labeled train queries per dataset (default: 500 => 1500 total)")
    parser.add_argument("--labels_jsonl", type=str, default="data/meta/crag_evaluator_train_labels.jsonl")
    parser.add_argument("--no_counterfactuals", action="store_true", help="Skip [2->3->1]/[2->4->3->1] counterfactual profiling during labeling")
    parser.add_argument("--label_only", action="store_true", help="Only generate labels JSONL and exit")
    parser.add_argument("--output_dir", type=str, default="models/thrifty-rag-crag-evaluator-1.5b")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1.0e-4)
    parser.add_argument("--head_lr_mult", type=float, default=5.0)
    parser.add_argument("--joule_lambda", type=float, default=2.5e-4, help="SMDP lambda used for internal dev-fold threshold calibration")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    records = generate_crag_labels(
        dataset_list=dataset_list,
        num_per_dataset=args.num_train_per_dataset,
        seed=args.seed,
        labels_jsonl=args.labels_jsonl,
        profile_counterfactuals=not args.no_counterfactuals,
    )
    if args.label_only:
        logger.info("CRAG labeling complete (%d records). Exiting (--label_only).", len(records))
        return

    meta = train_crag_evaluator(
        records=records,
        base_model_id=args.base_model,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        head_lr_mult=args.head_lr_mult,
        joule_lambda=args.joule_lambda,
        seed=args.seed,
    )
    logger.info("Supervised CRAG Evaluator training complete: %s", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
