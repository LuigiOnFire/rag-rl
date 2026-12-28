"""
05_train_grpo.py — Production GRPO Training for Thrifty RAG (SFT Warm-Start)
"""

import argparse
import json
import logging
import os
import random
import sys

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append(os.getcwd())

from src.agent.actions import build_action_mask, get_valid_action_mask
from src.env import cost_table as cost_table_mod
from src.rl.grpo_core import (
    BATCH_SIZE,
    CLIP_EPS,
    EVAL_EVERY,
    EVAL_SAMPLES,
    MAX_STEPS_PER_TRAJ,
    NUM_GENERATIONS,
    SAVE_EVERY,
    USE_WANDB,
    WANDB_PROJECT,
    KVCachedRouterSession,
    _DECOMPOSE_IDS,
    _DENSE_IDS,
    _GENERATE_IDS,
    _KEYWORD_IDS,
    _REASON_IDS,
    build_lr_scheduler,
    build_training_engine,
    compute_causal_returns,
    compute_reward,
    compute_step_advantages,
    get_action_token_tensor,
    grpo_loss,
    parse_save_steps,
    rollout_batch_parallel,
    rollout_one_trajectory,
    run_grpo_training_loop,
    sample_action,
    save_adapter_checkpoint,
)

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────

SFT_MODEL_PATH = "models/green-rag-sft-v1"
# Director backbone is explicitly decoupled from Ollama's SLM_MODEL worker env var.
BASE_MODEL_ID = os.getenv("DIRECTOR_MODEL", "Qwen/Qwen2.5-3B-Instruct")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

# Preserve module-level cache attribute for backward compatibility with tests
_ACTION_TOKEN_TENSOR = None


def main():
    parser = argparse.ArgumentParser(description="GRPO Training for Thrifty RAG (SFT Warm-Start)")
    parser.add_argument("--learning_rate", type=float, default=1.5e-6, help="Peak learning rate after warmup (default: 1.5e-6)")
    parser.add_argument("--lr_schedule", choices=["cosine", "constant"], default="cosine", help="LR decay schedule after warmup (default: cosine)")
    parser.add_argument("--warmup_updates", type=int, default=12, help="Linear warmup optimizer updates (default: 12)")
    parser.add_argument("--min_lr", type=float, default=5.0e-7, help="Absolute cosine decay floor LR (overrides --min_lr_ratio when set; default: 5.0e-7)")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1, help="Fallback cosine decay floor fraction of peak LR if --min_lr is None")
    parser.add_argument("--kl_coef", type=float, default=0.0015, help="KL divergence penalty beta (set 0.0 to skip reference forward pass)")
    parser.add_argument("--ent_coef", type=float, default=0.0, help="Optional always-on Shannon entropy bonus over valid actions (default: 0.0)")
    parser.add_argument("--ucb_coef", type=float, default=0.0, help="Annealed count-based UCB novelty bonus over deduplicated tool signatures (default: 0.0)")
    parser.add_argument("--ucb_window", type=int, default=256, help="Sliding-window rollout count for ToolSignatureUCB (default: 256)")
    parser.add_argument("--ucb_anneal_steps", type=int, default=1500, help="Linear anneal horizon (steps) for UCB bonus to reach 0.0 (default: 1500)")
    parser.add_argument("--pbrs_coef", type=float, default=0.0, help="Ng et al. (1999) SMDP potential-based evidence-gain shaping weight beta (default: 0.0)")
    parser.add_argument("--pbrs_anneal_steps", type=int, default=0, help="Linear anneal horizon (steps) for PBRS weight to reach 0.0 (default: 0=constant)")
    parser.add_argument("--decoupled-advantage", "--decoupled_advantage", dest="decoupled_advantage", action="store_true", help="Use GDPO-style decoupled accuracy (Dr. GRPO) + floored-std efficiency advantage over solved peers")
    parser.add_argument("--eff-adv-weight", "--eff_adv_weight", dest="eff_adv_weight", type=float, default=0.30, help="Weight on decoupled efficiency advantage term (default: 0.30)")
    parser.add_argument("--eff-std-floor", "--eff_std_floor", dest="eff_std_floor", type=float, default=0.05, help="Floor on solved-peer efficiency std to prevent noise blowup (default: 0.05)")
    parser.add_argument("--clip_eps", type=float, default=CLIP_EPS, help="Lower PPO clipping epsilon")
    parser.add_argument("--clip_eps_high", type=float, default=None, help="Optional upper DAPO Clip-Higher epsilon (defaults to --clip_eps)")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Questions per rollout step (default: 2)")
    parser.add_argument("--num_generations", type=int, default=NUM_GENERATIONS, help="Number of rollouts G per prompt (default: 4)")
    parser.add_argument("--sft_model_path", type=str, default=SFT_MODEL_PATH, help="Path to post-SFT LoRA adapter for reference/init")
    parser.add_argument("--base_model", type=str, default=None, help="Optional HF Director backbone ID (auto-detected from SFT adapter_config.json if omitted)")
    parser.add_argument("--cost_table_path", type=str, default=None, help="Optional path to calibrated cost_table JSON (e.g., per-backbone router calibration)")
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="AdamW beta1 momentum parameter")
    parser.add_argument("--danger_pay_base", type=float, default=0.10, help="Deprecated (retained for CLI compatibility)")
    parser.add_argument("--run_name", type=str, default="thrifty-rag-grpo-baseline")
    parser.add_argument("--output_dir", type=str, default="models/thrifty-rag-grpo-baseline")
    parser.add_argument("--gradient_accum", type=int, default=8)
    parser.add_argument("--joule_lambda", type=float, default=1.8e-4, help="SMDP energy discount coefficient (J^-1)")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed for dataset order and sampling")
    parser.add_argument("--resume_from", type=str, default=None, help="Path to checkpoint directory to resume from")
    parser.add_argument("--start_step", type=int, default=0, help="Step number to resume training from")
    parser.add_argument("--datasets", type=str, default="hotpot", help="Comma-separated dataset names, e.g., 'hotpot' or 'hotpot,squad,nq'")
    parser.add_argument(
        "--corpus_type",
        type=str,
        default=None,
        choices=["fullwiki", "squad_wiki", "dpr_wiki"],
        help="Optional single-corpus override (by default each dataset uses its matched corpus)",
    )
    parser.add_argument("--total_steps", type=int, default=2000, help="Total training steps")
    parser.add_argument("--save_every", type=int, default=SAVE_EVERY, help="Save latest checkpoint every N steps")
    parser.add_argument(
        "--save_steps",
        type=str,
        default="",
        help="Optional comma-separated step numbers to snapshot as step_<N> (e.g. '500,750,1000')",
    )
    parser.add_argument("--eval_every", type=int, default=EVAL_EVERY, help="Run validation eval every N steps")
    parser.add_argument("--eval_samples", type=int, default=EVAL_SAMPLES, help="Number of validation samples per eval")
    parser.add_argument(
        "--keep_all_checkpoints",
        action="store_true",
        help="Also retain every step_<N> checkpoint at --save_every in addition to latest/ and best/",
    )
    parser.add_argument("--tb_dir", "--tb-dir", dest="tb_dir", type=str, default=None, help="TensorBoard log directory (default: runs/<run_name>)")
    parser.add_argument("--no_tb", "--no-tb", dest="no_tb", action="store_true", help="Disable TensorBoard logging")
    parser.add_argument("--no_wandb", "--no-wandb", dest="no_wandb", action="store_true", help="Disable Weights & Biases logging")
    parser.add_argument("--no-kv-cache", "--no_kv_cache", dest="no_kv_cache", action="store_true", help="Disable prefix KV-cache reuse during rollouts")
    # Contingency mechanisms (disabled by default per RESEARCH_PLAN.md Section 3)
    parser.add_argument(
        "--use-action-mask",
        "--use_action_mask",
        dest="use_action_mask",
        action="store_true",
        default=False,
        help="Enable 3-invariant structural execution action masking (default: disabled)",
    )
    parser.add_argument(
        "--no-action-mask",
        "--no_action_mask",
        dest="use_action_mask",
        action="store_false",
        help="Disable structural execution action masking (default)",
    )
    parser.add_argument(
        "--force-trajectory",
        "--force_trajectory",
        dest="no_force_trajectory",
        action="store_false",
        default=True,
        help="Contingency #2: force g=0 root decomposition exploration (default: organic 4-rollout)",
    )
    parser.add_argument(
        "--no-force-trajectory",
        "--no_force_trajectory",
        dest="no_force_trajectory",
        action="store_true",
        help="Organic 4-rollout sampling without forced decomposition (default)",
    )
    # Internal ablations (RESEARCH_PLAN.md Section 2)
    parser.add_argument(
        "--uniform-returns",
        "--uniform_returns",
        dest="uniform_returns",
        action="store_true",
        help="Ablation: broadcast trajectory return G_{i,0} to all steps instead of Bellman causal G_{i,t}",
    )
    parser.add_argument(
        "--no-kl-decoupling",
        "--no_kl_decoupling",
        dest="no_kl_decoupling",
        action="store_true",
        help="Ablation: keep kl_coef active even on all-pass rollout groups",
    )
    parser.add_argument(
        "--step-cost-proxy",
        "--step_cost_proxy",
        dest="step_cost_proxy",
        type=float,
        nargs="?",
        const=150.0,
        default=0.0,
        help="Baseline ablation: replace physical step Joules with a flat per-step hop proxy cost (default: 0.0=disabled; flag alone uses 150.0)",
    )

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.cost_table_path:
        os.environ["COST_TABLE_PATH"] = args.cost_table_path
        cost_table_mod.COST_TABLE_PATH = args.cost_table_path
        cost_table_mod.reload_cost_table(args.cost_table_path)
        logger.info("Using custom calibrated cost table: %s", args.cost_table_path)

    sft_path = args.sft_model_path
    base_model_id = args.base_model
    if not base_model_id:
        adapter_cfg_path = os.path.join(sft_path, "adapter_config.json")
        if os.path.isfile(adapter_cfg_path):
            try:
                with open(adapter_cfg_path, "r", encoding="utf-8") as f:
                    base_model_id = json.load(f).get("base_model_name_or_path")
            except Exception as exc:
                logger.warning("Could not read base_model_name_or_path from %s: %s", adapter_cfg_path, exc)
    base_model_id = base_model_id or BASE_MODEL_ID

    tokenizer = AutoTokenizer.from_pretrained(sft_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    logger.info("Loading Base Model in native BF16: %s...", base_model_id)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    logger.info("Setting up LoRA reference and active adapters from SFT: %s...", sft_path)
    model = PeftModel.from_pretrained(
        base_model, sft_path, adapter_name="reference", is_trainable=False
    )
    active_adapter_path = args.resume_from if args.resume_from else sft_path
    if os.path.isdir(os.path.join(active_adapter_path, "active_rl")):
        active_adapter_path = os.path.join(active_adapter_path, "active_rl")

    logger.info("Loading active_rl adapter from: %s", active_adapter_path)
    model.load_adapter(active_adapter_path, adapter_name="active_rl", is_trainable=True)

    run_grpo_training_loop(model, tokenizer, args, device, reference_mode="adapter")


if __name__ == "__main__":
    main()
