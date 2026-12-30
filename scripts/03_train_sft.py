import argparse
import dataclasses
import glob
import logging
import os
import random
import sys
import time
from typing import Any, Dict, List, Union

import torch
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
)
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

sys.path.append(os.getcwd())
from src.agent import actions
from src.train.dataset import load_and_clean_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- CONFIG ---
# Director backbone is explicitly decoupled from Ollama's SLM_MODEL worker env var.
BASE_MODEL = os.getenv("DIRECTOR_MODEL", "Qwen/Qwen2.5-3B-Instruct")
RUN_LOGS_DIR = "data/trajectories"
OUTPUT_DIR = "models/green-rag-sft-v1"

COMPLEX_ACTION_IDS = {
    actions.ACTION_RSN_SLM,
    actions.ACTION_RSN_LLM,
    actions.ACTION_DEC_LLM,
    actions.ACTION_DEC_RSN,
}
COMPLEX_ACTION_MULTIPLIER = 2.0  # Normalized down from 4.0 to prevent overfitting
DATASET_SEED = 42


class CompletionOnlyCollator(DataCollatorForLanguageModeling):
    """
    Robust completion-only collator that searches for the final 'Action:' template
    and masks all preceding prompt tokens with -100.

    Truncation guard: if a prompt exceeded max_length and truncated off the final
    ` Action: <id>` completion, the reverse scan could otherwise land on an earlier
    `Action:` inside the prompt's History block. If more than `max_completion_tokens`
    non-pad tokens follow `found_idx`, we mask the entire example to -100 instead of
    computing loss over prompt text.
    """

    def __init__(
        self,
        tokenizer: Any,
        response_template: str = "Action:",
        max_completion_tokens: int = 4,
    ):
        super().__init__(tokenizer=tokenizer, mlm=False)
        self.response_template = response_template
        self.max_completion_tokens = max_completion_tokens
        # Cache token IDs for variations with and without leading space/newline
        self.target_token_variants = [
            self.tokenizer.encode(response_template, add_special_tokens=False),
            self.tokenizer.encode(" " + response_template, add_special_tokens=False),
            self.tokenizer.encode("\n" + response_template, add_special_tokens=False),
        ]

    def torch_call(self, examples: List[Union[List[int], Any, Dict[str, Any]]]) -> Dict[str, Any]:
        # trl>=1.x pre-populates an unpadded `labels` column; drop it before tokenizer.pad()
        # so DataCollatorForLanguageModeling builds padded labels from input_ids cleanly.
        clean_examples = [
            {k: v for k, v in ex.items() if k != "labels"} if isinstance(ex, dict) else ex
            for ex in examples
        ]
        batch = super().torch_call(clean_examples)
        labels = batch["labels"].clone()
        pad_id = getattr(self.tokenizer, "pad_token_id", None)

        for i in range(len(examples)):
            found_idx = -1
            seq_len = len(labels[i])

            for target_tokens in self.target_token_variants:
                target_len = len(target_tokens)
                if target_len == 0 or target_len > seq_len:
                    continue
                target_t = torch.tensor(target_tokens, device=labels.device)

                for idx in range(seq_len - target_len, -1, -1):
                    if torch.all(labels[i][idx : idx + target_len] == target_t):
                        candidate_end = idx + target_len
                        if candidate_end > found_idx:
                            found_idx = candidate_end
                        break

            if found_idx == -1:
                logger.warning("Response template not found in sample. Masking entire sample.")
                labels[i][:] = -100
                continue

            # Count non-pad / non-masked tokens after the matched template
            tail = labels[i][found_idx:]
            tail_list = tail.tolist() if hasattr(tail, "tolist") else list(tail.data)
            non_pad_tail = [
                tok for tok in tail_list if tok != -100 and (pad_id is None or tok != pad_id)
            ]

            if len(non_pad_tail) == 0 or len(non_pad_tail) > self.max_completion_tokens:
                logger.warning(
                    "Truncated or misaligned sample detected (%d tokens after last '%s'); masking entire sample.",
                    len(non_pad_tail),
                    self.response_template,
                )
                labels[i][:] = -100
            else:
                labels[i][:found_idx] = -100

        batch["labels"] = labels
        return batch


def _build_sft_config(args: argparse.Namespace) -> SFTConfig:
    """Build SFTConfig compatibly across transformers 4.x and 5.x / trl versions."""
    field_names = (
        {f.name for f in dataclasses.fields(SFTConfig)}
        if dataclasses.is_dataclass(SFTConfig)
        else set()
    )
    kwargs: Dict[str, Any] = {
        "output_dir": args.output_dir,
        "dataset_text_field": "text",
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.learning_rate,
        "logging_steps": 10,
        "num_train_epochs": args.epochs,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_torch",
        "save_strategy": "steps",
        "save_steps": 50,
        "save_total_limit": 3,
        "bf16": True,
        "report_to": "none",
    }
    if "max_length" in field_names:
        kwargs["max_length"] = args.max_length
    elif "max_seq_length" in field_names:
        kwargs["max_seq_length"] = args.max_length

    # transformers>=5 removed warmup_ratio in favor of float warmup_steps; 4.x expects warmup_ratio
    if "warmup_ratio" in field_names:
        kwargs["warmup_ratio"] = 0.05
    else:
        kwargs["warmup_steps"] = 0.05

    return SFTConfig(**kwargs)


def main():
    parser = argparse.ArgumentParser(description="Train SFT warm-start Director policy.")
    parser.add_argument("--base-model", default=BASE_MODEL, help="HF model ID for the Director.")
    parser.add_argument("--trajectories-dir", default=RUN_LOGS_DIR, help="Directory holding run_*/gold_trajectories.jsonl.")
    parser.add_argument("--trajectory-files", nargs="*", default=None, help="Explicit list of gold_trajectories.jsonl files.")
    parser.add_argument(
        "--latest-run-only",
        action="store_true",
        help="Train only on the most recent run_*/gold_trajectories.jsonl (prevents mixing legacy runs).",
    )
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Output directory for SFT LoRA adapter.")
    parser.add_argument("--max-length", type=int, default=4096, help="Max token sequence length (default: 4096).")
    parser.add_argument("--epochs", type=int, default=2, help="Number of SFT epochs (default: 2).")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device batch size (default: 4).")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4).")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="SFT learning rate (default: 2e-4).")
    parser.add_argument("--seed", type=int, default=DATASET_SEED, help="Dataset oversampling seed (default: 42).")
    parser.add_argument(
        "--max-episodes-per-strategy",
        type=int,
        default=None,
        help="Optional cap on episodes per Oracle strategy (dataset-stratified) to prevent [2->0] SFT collapse.",
    )
    parser.add_argument(
        "--min-episodes-per-strategy",
        type=int,
        default=None,
        help="Optional floor to mildly upsample rare winning strategies (capped at 3x repetition).",
    )
    args = parser.parse_args()

    logger.info("Loading Tokenizer for %s...", args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 1. Discover Trajectory Files
    if args.trajectory_files:
        jsonl_files = list(args.trajectory_files)
    else:
        jsonl_files = sorted(glob.glob(f"{args.trajectories_dir}/**/gold_trajectories.jsonl", recursive=True))
        if args.latest_run_only and jsonl_files:
            jsonl_files = [max(jsonl_files, key=os.path.getmtime)]

    if not jsonl_files:
        logger.error("No training data found in %s/**/gold_trajectories.jsonl", args.trajectories_dir)
        return

    logger.info("Using %d trajectory file(s): %s", len(jsonl_files), jsonl_files)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = f"data/sft_runs/run_{run_id}"
    os.makedirs(run_dir, exist_ok=True)

    # 2. Build Dataset
    oversample_config = {
        "complex_action_ids": COMPLEX_ACTION_IDS,
        "complex_multiplier": COMPLEX_ACTION_MULTIPLIER,
        "max_episodes_per_strategy": args.max_episodes_per_strategy,
        "min_episodes_per_strategy": args.min_episodes_per_strategy,
    }
    rng = random.Random(args.seed)
    dataset = load_and_clean_dataset(jsonl_files, tokenizer, oversample_config, rng)
    if len(dataset) == 0:
        logger.error("Loaded dataset is empty. Halting.")
        return

    logger.info("Loaded %d formatted training samples.", len(dataset))
    dataset.select(range(min(50, len(dataset)))).to_json(
        f"{run_dir}/dataset_preview.json", orient="records", lines=True
    )

    # 3. Model Loading (Native BF16 on L40S)
    logger.info("Loading base model in native bfloat16...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        use_cache=False,
    )

    # 4. LoRA Setup (Targeting all linear matrices)
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # 5. Training Arguments
    training_args = _build_sft_config(args)
    collator = CompletionOnlyCollator(tokenizer=tokenizer, response_template="Action:")

    trainer = SFTTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        data_collator=collator,
    )

    logger.info("Starting SFT training pass...")
    trainer.train()

    logger.info("Saving final adapter model to %s...", args.output_dir)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("SFT stage complete and saved successfully.")


if __name__ == "__main__":
    main()
