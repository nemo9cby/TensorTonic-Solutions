import torch

def assistant_only_sft_mask(
    input_ids: torch.Tensor, role_ids: torch.Tensor,
    attention_mask: torch.Tensor, assistant_role: int = 1,
) -> dict:
    """
    Returns a dict: labels (input token dtype), loss_mask (Boolean tensor).
    """
    
    # create like input_id  labels, loss_mask dtype bool
    # role_ids = assistant_role
    # label 为 input id 整体左移1 位，然后补上 0
    # role_id 也左移一位，右边补0
    # label 在位置为 role_id 1 时且 attention mask true 时保留原值，otherwise -100

    labels = torch.full_like(input_ids, -100)
    loss_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    loss_mask[:, :-1] = (
        (role_ids[:, 1:] == assistant_role)
        & attention_mask[:, 1:]
        & attention_mask[:, :-1]
    )

    labels[:, :-1] = torch.where(
    loss_mask[:, :-1],
    input_ids[:, 1:],
    -100)
    
    return {"labels": labels, "loss_mask": loss_mask}
