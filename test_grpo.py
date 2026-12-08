import pytest
import torch
from train_grpo import balanced_camel_case_reward, training_args


def test_exact_match():
    prompts = ["Convert 'vpc_id' to camelCase."]
    completions = ["vpcId"]
    ground_truth = ["vpcId"]
    rewards = balanced_camel_case_reward(prompts, completions, ground_truth)
    assert rewards[0] == 1.0


def test_partial_heuristics():
    prompts = ["Convert 'vpc_id' to camelCase."]
    completions = ["vpcid"]
    ground_truth = ["vpcId"]
    rewards = balanced_camel_case_reward(prompts, completions, ground_truth)
    assert rewards[0] == pytest.approx(0.9)


def test_failure_case():
    prompts = ["Convert 'vpc_id' to camelCase."]
    completions = ["vpc_id"]
    ground_truth = ["vpcId"]
    rewards = balanced_camel_case_reward(prompts, completions, ground_truth)
    assert rewards[0] == pytest.approx(0.2)


def test_grpo_group_sampling_and_advantage_normalization():
    assert training_args.num_generations >= 2

    prompts = ["Convert 'user_account_id' to camelCase."] * training_args.num_generations
    completions = ["userAccountId", "useraccountid", "user_account_id", "userAccountId"]
    ground_truth = ["userAccountId"] * training_args.num_generations

    rewards = torch.tensor(
        balanced_camel_case_reward(prompts, completions, ground_truth),
        dtype=torch.float32,
    )
    assert rewards.shape[0] == training_args.num_generations

    advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)

    assert torch.isclose(advantages.mean(), torch.tensor(0.0), atol=1e-6)
    assert advantages[0] > 0
    assert advantages[2] < 0

    tied_rewards = torch.ones(training_args.num_generations, dtype=torch.float32)
    tied_advantages = (tied_rewards - tied_rewards.mean()) / (
        tied_rewards.std(unbiased=False) + 1e-8
    )
    assert torch.allclose(tied_advantages, torch.zeros_like(tied_advantages), atol=1e-6)