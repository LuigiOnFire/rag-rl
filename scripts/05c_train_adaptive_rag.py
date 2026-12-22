"""
05c_train_adaptive_rag.py — Train Stack-Matched Adaptive-RAG Query Complexity Classifier

Faithful reproduction of Jeong et al. (2024) on our exact Qwen2.5 + Lucene/FAISS HNSW stack:
  1. Silver Oracle Labeling (strictly on `train` splits — zero overlap with `validation`):
     Profiles the three static execution tiers (`direct_llm`, `fixed_2_1`, `ircot`) on
     balanced training questions across `hotpot`, `squad`, and `nq`, labeling each query with
     the cheapest tier that answers it accurately (with dataset inductive prior fallback for
     unsolved queries, or optional drop). Labels are cached to JSONL for instant retraining.
  2. Classifier Training:
     Fine-tunes a lightweight LoRA adapter + 3-class linear head on `Qwen/Qwen2.5-1.5B-Instruct`
     (exact backbone parity with the flagship Thrifty RAG Director) with class-balanced cross-entropy.
"""

import argparse
import copy
import json
import logging
import os
import random
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append(os.getcwd())

from src.agent import actions
from src.baselines.adaptive_rag import (
    ADAPTIVE_TIERS,
    ADAPTIVE_TIER_NAMES,
    DATASET_COMPLEXITY_PRIOR,
    create_adaptive_classifier_head,
    format_adaptive_rag_prompt,
    forward_adaptive_logits,
    save_adaptive_classifier,
    select_adaptive_tier_label,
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

TIER_ACTION_PLANS: Dict[int, List[int]] = {
    0: [actions.ACTION_GEN_LLM],
    1: [actions.ACTION_RET_KEY, actions.ACTION_GEN_LLM],
    2: [actions.ACTION_RET_KEY, actions.ACTION_RSN_SLM, actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM],
}


def _run_static_tier(engine, question: str, answer: str, dataset: str, tier_id: int) -> str:
    state = create_initial_state(question, answer, dataset=dataset)
    for aid in TIER_ACTION_PLANS[tier_id]:
        try:
            state = engine.step(state, aid)
        except Exception as exc:
            logger.warning("Tier %d step %d failed: %s", tier_id, aid, exc)
            return ""
        if state.get("status") in ("SOLVED", "FAILED"):
            break
    return str(state.get("answer") or "").strip()


def generate_silver_labels(
    dataset_list: List[str],
    num_per_dataset: int,
    seed: int,
    labels_jsonl: str,
    unsolved_policy: str = "prior",
    prior_only: bool = False,
) -> List[Dict[str, Any]]:
    """
    Generate (or resume) Adaptive-RAG silver complexity labels strictly from `train` splits.
    """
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
        logger.info("Loaded %d existing silver labels from %s", len(existing), labels_jsonl)

    target_total = num_per_dataset * len(dataset_list)
    if len(existing) >= target_total:
        return existing[:target_total]

    if os.path.dirname(labels_jsonl):
        os.makedirs(os.path.dirname(labels_jsonl), exist_ok=True)

    judge = SoftJudge()
    engine = None if prior_only else build_training_engine(dataset_list, index_type="hnsw")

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
                idx = 0
                while ds_have < num_per_dataset:
                    try:
                        sample = next(it)
                    except StopIteration:
                        break
                    idx += 1
                    q = sample["question"]
                    gt = sample["answer"]
                    gold_refs = sample.get("answers") or [gt]
                    if (ds, q) in seen_keys:
                        continue

                    if prior_only:
                        tier_correct = {}
                        label = int(DATASET_COMPLEXITY_PRIOR.get(ds, 2))
                    else:
                        tier_correct = {}
                        # Cost-ordered waterfall: stop as soon as a cheaper tier succeeds!
                        for tier_id in (0, 1, 2):
                            pred = _run_static_tier(engine, q, gt, ds, tier_id)
                            ok = False
                            if pred:
                                ok, _ = judge.judge(pred, gold_refs, q)
                            tier_correct[tier_id] = bool(ok)
                            if ok:
                                break
                        label = select_adaptive_tier_label(
                            tier_correct, dataset=ds, unsolved_policy=unsolved_policy
                        )

                    if label is None:
                        continue

                    rec = {
                        "dataset": ds,
                        "question": q,
                        "label": int(label),
                        "tier_name": ADAPTIVE_TIER_NAMES[int(label)],
                        "tier_correct": {str(k): bool(v) for k, v in tier_correct.items()},
                    }
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    existing.append(rec)
                    seen_keys.add((ds, q))
                    ds_have += 1

                    if ds_have % 25 == 0 or ds_have == num_per_dataset:
                        dist = Counter(r["label"] for r in existing if r["dataset"] == ds)
                        logger.info(
                            "[Silver Labeling | %s] %d/%d | Label counts: %s",
                            ds, ds_have, num_per_dataset, dict(sorted(dist.items())),
                        )
    finally:
        if engine is not None:
            engine.stop()

    return existing


def _macro_f1(y_true: List[int], y_pred: List[int], num_classes: int = 3) -> float:
    f1s = []
    for c in range(num_classes):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def train_classifier(
    records: List[Dict[str, Any]],
    base_model_id: str,
    output_dir: str,
    epochs: int = 4,
    batch_size: int = 8,
    grad_accum: int = 2,
    learning_rate: float = 1.0e-4,
    head_lr_mult: float = 5.0,
    val_fraction: float = 0.15,
    seed: int = 42,
    lora_r: int = 16,
    lora_alpha: int = 32,
    use_class_weights: bool = False,
) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Stratified split on (dataset, label)
    buckets: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for rec in records:
        buckets.setdefault((str(rec.get("dataset", "")), int(rec["label"])), []).append(rec)

    train_data: List[Dict[str, Any]] = []
    val_data: List[Dict[str, Any]] = []
    rng = random.Random(seed)
    for key in sorted(buckets.keys()):
        items = list(buckets[key])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_fraction))) if len(items) >= 4 else 0
        val_data.extend(items[:n_val])
        train_data.extend(items[n_val:])

    label_counts = Counter(int(r["label"]) for r in train_data)
    logger.info(
        "Training Adaptive-RAG classifier (%s): train=%d, val=%d | train label counts=%s",
        base_model_id, len(train_data), len(val_data), dict(sorted(label_counts.items())),
    )

    # Class weights: unweighted by default (matches Jeong et al. 2024; avoids over-predicting Class 0)
    if use_class_weights:
        total_train = max(1, len(train_data))
        class_weights = []
        for c in range(len(ADAPTIVE_TIERS)):
            cnt = label_counts.get(c, 0)
            w = (total_train / (len(ADAPTIVE_TIERS) * cnt)) if cnt > 0 else 1.0
            class_weights.append(min(4.0, max(0.25, w)))
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
        logger.info("Using inverse-frequency class weights: %s", [round(w, 3) for w in class_weights])
    else:
        weight_tensor = None
        logger.info("Using unweighted cross-entropy loss (Jeong et al. 2024 style).")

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

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    classifier_head = create_adaptive_classifier_head(base_model.config.hidden_size, device)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(classifier_head.parameters())
    optimizer = AdamW(
        [
            {"params": lora_params, "lr": learning_rate, "weight_decay": 0.01},
            {"params": head_params, "lr": learning_rate * head_lr_mult, "weight_decay": 0.01},
        ]
    )

    best_score = -1.0
    best_meta: Dict[str, Any] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        classifier_head.train()
        rng.shuffle(train_data)
        optimizer.zero_grad()

        running_loss = 0.0
        n_batches = 0
        for b_start in range(0, len(train_data), batch_size):
            batch = train_data[b_start : b_start + batch_size]
            prompts = [format_adaptive_rag_prompt(r["question"]) for r in batch]
            targets = torch.tensor([int(r["label"]) for r in batch], dtype=torch.long, device=device)
            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(device)

            logits = forward_adaptive_logits(model, classifier_head, inputs)
            loss = F.cross_entropy(logits, targets, weight=weight_tensor) if weight_tensor is not None else F.cross_entropy(logits, targets)
            (loss / max(1, grad_accum)).backward()
            running_loss += float(loss.item())
            n_batches += 1

            if n_batches % grad_accum == 0 or (b_start + batch_size) >= len(train_data):
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

        # Validation evaluation
        model.eval()
        classifier_head.eval()
        y_true: List[int] = []
        y_pred: List[int] = []
        eval_set = val_data if val_data else train_data[:64]
        with torch.no_grad():
            for b_start in range(0, len(eval_set), batch_size):
                batch = eval_set[b_start : b_start + batch_size]
                prompts = [format_adaptive_rag_prompt(r["question"]) for r in batch]
                inputs = tokenizer(
                    prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
                ).to(device)
                logits = forward_adaptive_logits(model, classifier_head, inputs)
                preds = torch.argmax(logits, dim=-1).cpu().tolist()
                y_pred.extend(int(p) for p in preds)
                y_true.extend(int(r["label"]) for r in batch)

        val_acc = float(np.mean([yt == yp for yt, yp in zip(y_true, y_pred)])) if y_true else 0.0
        val_f1 = _macro_f1(y_true, y_pred, num_classes=len(ADAPTIVE_TIERS))
        pred_dist = dict(sorted(Counter(y_pred).items()))
        logger.info(
            "Epoch %d/%d | Train Loss: %.4f | Val Acc: %.4f | Val Macro-F1: %.4f | Val Pred Dist: %s",
            epoch, epochs, running_loss / max(1, n_batches), val_acc, val_f1, pred_dist,
        )

        if val_f1 >= best_score:
            best_score = val_f1
            best_meta = {
                "base_model_name_or_path": base_model_id,
                "tier_map": {str(k): v for k, v in ADAPTIVE_TIERS.items()},
                "class_names": {str(k): v for k, v in ADAPTIVE_TIER_NAMES.items()},
                "best_epoch": epoch,
                "train_samples": len(train_data),
                "val_samples": len(val_data),
                "train_label_counts": {str(k): int(v) for k, v in sorted(label_counts.items())},
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
                "val_pred_counts": {str(k): int(v) for k, v in sorted(pred_dist.items())},
                "use_class_weights": bool(use_class_weights),
            }
            save_adaptive_classifier(model, classifier_head, tokenizer, output_dir, best_meta)
            logger.info("Saved best Adaptive-RAG classifier checkpoint to %s (macro-F1=%.4f)", output_dir, val_f1)

    return best_meta


def main():
    parser = argparse.ArgumentParser(description="Train Stack-Matched Adaptive-RAG Complexity Classifier")
    parser.add_argument("--base_model", type=str, default=os.getenv("DIRECTOR_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--datasets", type=str, default="hotpot,squad,nq")
    parser.add_argument("--num_train_per_dataset", type=int, default=500, help="Labeled train queries per dataset (default: 500 => 1500 total)")
    parser.add_argument("--labels_jsonl", type=str, default="data/meta/adaptive_rag_train_labels.jsonl")
    parser.add_argument("--unsolved_policy", choices=["prior", "drop"], default="prior")
    parser.add_argument("--prior_only", action="store_true", help="Skip worker rollouts and use dataset complexity priors only")
    parser.add_argument("--label_only", action="store_true", help="Only generate silver labels JSONL and exit")
    parser.add_argument("--use_class_weights", action="store_true", default=False, help="Optional inverse-frequency class weights (default: False / unweighted CE)")
    parser.add_argument("--output_dir", type=str, default="models/thrifty-rag-adaptive-rag-1.5b")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1.0e-4)
    parser.add_argument("--head_lr_mult", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    records = generate_silver_labels(
        dataset_list=dataset_list,
        num_per_dataset=args.num_train_per_dataset,
        seed=args.seed,
        labels_jsonl=args.labels_jsonl,
        unsolved_policy=args.unsolved_policy,
        prior_only=args.prior_only,
    )
    if args.label_only:
        logger.info("Silver labeling complete (%d records). Exiting (--label_only).", len(records))
        return

    meta = train_classifier(
        records=records,
        base_model_id=args.base_model,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        head_lr_mult=args.head_lr_mult,
        seed=args.seed,
        use_class_weights=args.use_class_weights,
    )
    logger.info("Adaptive-RAG classifier training complete: %s", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
