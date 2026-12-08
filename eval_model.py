import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def balanced_camel_case_reward(prompts, completions, ground_truth, **kwargs):
    rewards = []
    for comp, truth in zip(completions, ground_truth):
        clean_out = comp.strip()
        truth = truth.strip()

        if clean_out == truth:
            rewards.append(1.0)
            continue

        score = 0.0
        if "_" not in clean_out and clean_out:
            score += 0.3
        if clean_out and clean_out[0].islower():
            score += 0.2
        if clean_out.isalnum():
            score += 0.2
        if clean_out.lower() == truth.lower():
            score += 0.2

        rewards.append(min(score, 0.9))
    return rewards


def find_latest_checkpoint(out_dir="./grpo_camelcase_out"):
    if not os.path.isdir(out_dir):
        return None
    checkpoints = [
        os.path.join(out_dir, d)
        for d in os.listdir(out_dir)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(out_dir, d))
    ]
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda p: int(p.rsplit("-", 1)[-1]))
    return checkpoints[-1]


def score_prompts(model, tokenizer, prompts, ground_truth, batch_size=8):
    model.eval()
    completions = []

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(model.device)

        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        for row in outputs:
            gen_ids = row[input_len:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            completions.append(text)

    rewards = balanced_camel_case_reward(prompts, completions, ground_truth)
    return np.array(rewards, dtype=float), completions


def plot_comparisons(base_rewards, tuned_rewards):
    # Bar chart: Average reward before vs. after GRPO
    means = [base_rewards.mean(), tuned_rewards.mean()]
    labels = ["Base Model", "GRPO Trained"]

    plt.figure(figsize=(6.5, 4.5))
    bars = plt.bar(labels, means, color=["#7f8c8d", "#2b5c8f"], width=0.45)
    plt.ylim(0, 1.12)
    plt.ylabel("Average Reward (0.0 to 1.0)")
    plt.title("Average Reward Before vs. After GRPO")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, means):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.03,
            f"{val:.3f}",
            ha="center",
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig("avg_reward_comparison.png", dpi=300)
    plt.close()

    # Scatter plot: Per-prompt reward before vs. after GRPO
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(base_rewards, tuned_rewards, alpha=0.75, edgecolors="k", linewidths=0.5)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="No change (y = x)")
    plt.xlim(-0.05, 1.05)
    plt.ylim(-0.05, 1.05)
    plt.xlabel("Base Model Reward")
    plt.ylabel("GRPO Model Reward")
    plt.title("Per-Prompt Reward Before vs. After GRPO")
    plt.legend()
    plt.tight_layout()
    plt.savefig("per_prompt_reward_scatter.png", dpi=300)
    plt.close()


def main():
    ckpt_path = os.environ.get("GRPO_MODEL_PATH") or find_latest_checkpoint()
    if not ckpt_path:
        raise FileNotFoundError(
            "No checkpoint found in ./grpo_camelcase_out. "
            "Set save_strategy='epoch' in train_grpo.py and run training first."
        )

    df = pd.read_csv("samples.csv")
    split_idx = max(1, int(len(df) * 0.8))
    eval_df = df.iloc[split_idx:].reset_index(drop=True)
    prompts = eval_df["prompt_text"].astype(str).tolist()
    ground_truth = eval_df["ground_truth"].astype(str).tolist()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=dtype,
        device_map="auto",
    )
    base_rewards, _ = score_prompts(base_model, tokenizer, prompts, ground_truth)
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tuned_model = AutoModelForCausalLM.from_pretrained(
        ckpt_path,
        torch_dtype=dtype,
        device_map="auto",
    )
    tuned_rewards, tuned_completions = score_prompts(
        tuned_model, tokenizer, prompts, ground_truth
    )

    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Evaluated {len(prompts)} prompts:")
    print(f"  Base model mean reward : {base_rewards.mean():.4f}")
    print(f"  GRPO model mean reward : {tuned_rewards.mean():.4f}")
    for p, t, c, r in zip(
        prompts[:5], ground_truth[:5], tuned_completions[:5], tuned_rewards
    ):
        print(f"  Sample: '{p}' -> '{c}' (expected '{t}', reward={r:.2f})")

    plot_comparisons(base_rewards, tuned_rewards)
    print("Saved avg_reward_comparison.png and per_prompt_reward_scatter.png")


if __name__ == "__main__":
    main()