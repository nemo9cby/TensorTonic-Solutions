import torch

def grpo_group_advantages(
    rewards: torch.Tensor, group_ids: torch.Tensor, epsilon: int | float = 1e-8,
) -> dict:
    """
    Returns a dict: advantages (reward dtype), active_group_mask (Boolean tensor), active_group_count (int).
    """

    # I could only think of a for loop method to map rewards to each group id ... 

    groups = torch.unique(group_ids, sorted=True)
    advantages = torch.zeros_like(rewards)
    active_group_mask = torch.zeros_like(groups, dtype=torch.bool)
    # create bool tensor of len num of groups
    for group in groups:
        mask = group_ids == group
        group_rewards = rewards[mask] # what i learn here is to first define mask as a seperate variable
        mu = group_rewards.mean()
        sigma = group_rewards.std(correction=0)
        advantages[mask] = (group_rewards - mu) / (sigma + epsilon)
        # active_group_mask[group] = (advantages[mask] != 0).any() # this has problem for floating error
        active_group_mask[group] = not all(group_rewards == group_rewards[0])
        # select the index of the ith group,
        # select the rewards from the ith group based on the index 
        # clone a tensor from rewards
        # (a[i:j] - mean(rewards[i:j]) / (std(rewards[i:j]) + e)
        # if at least one adv non 0 
        # active group mask = True
    active_group_count = active_group_mask.sum().item()
    # count true in active group mask tensor
    
    return {"advantages": advantages, "active_group_mask": active_group_mask, "active_group_count": active_group_count}
    # rewards shape # (B, s)
    
    # return xx 
