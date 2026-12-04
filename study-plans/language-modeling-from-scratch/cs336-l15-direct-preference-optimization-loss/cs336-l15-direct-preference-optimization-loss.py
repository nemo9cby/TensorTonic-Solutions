import torch
import torch.nn.functional as F

def direct_preference_optimization_loss(
    policy_chosen: torch.Tensor, policy_rejected: torch.Tensor,
    reference_chosen: torch.Tensor, reference_rejected: torch.Tensor,
    beta: int | float, label_smoothing: int | float = 0.0,
) -> dict:
    """
    Returns a dict: loss, per_example_loss, chosen_rewards, rejected_rewards, preference_accuracy (tensors).
    """
    
    z = beta *((policy_chosen - policy_rejected) - (reference_chosen - reference_rejected))
    per_pair_loss = -(1-label_smoothing) * F.logsigmoid(z) - label_smoothing*F.logsigmoid(-z)
    loss = per_pair_loss.mean()
    chosen_reward = beta * (policy_chosen - reference_chosen)
    rejected_reward = beta * (policy_rejected - reference_rejected)
    preference_accuracy = (chosen_reward>rejected_reward).float().mean()

    return {"loss" : loss , "per_example_loss": per_pair_loss, "chosen_rewards": chosen_reward, "rejected_rewards":rejected_reward, "preference_accuracy": preference_accuracy}
