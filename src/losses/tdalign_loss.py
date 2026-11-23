import torch
from . import register_loss

def compute_target_dependency(targets, last_input_step=None):
    # d_{t+1} = x_{t+1} - x_t          (needs the real last observed input step)
    # d_{t+i} = x_{t+i} - x_{t+i-1},   for i = 2..H (within-window)
    rest_steps = targets[:, 1:, :] - targets[:, :-1, :]

    if last_input_step is None:
        return rest_steps  # falls back to H-1 length, matches D_hat's fallback

    first_step = targets[:, 0:1, :] - last_input_step
    return torch.cat([first_step, rest_steps], dim=1)

def compute_prediction_dependency(outputs, last_input_step=None):
    # d_hat_{t+1} = x_hat_{t+1} - x_t  (needs last observed input step, x_t)
    # d_hat_{t+i} = x_hat_{t+i} - x_hat_{t+i-1}, for i = 2..H
    rest_steps = outputs[:, 1:, :] - outputs[:, :-1, :]

    if last_input_step is None:
        return rest_steps

    first_step = outputs[:, 0:1, :] - last_input_step
    return torch.cat([first_step, rest_steps], dim=1)

@register_loss("tdalign_loss")
def tdalign_loss(outputs, targets, last_input_step=None, base_loss: str = "mse"):
    """
    outputs, targets: (batch_size, H, n_vars)
    last_input_step: optional (batch_size, 1, n_vars) -- the last observed step x_t
                      from the input window, needed for d_{t+1}/d_hat_{t+1} per Eq. 3.
                      When provided (normal case, via trainer.py), D and D_hat are
                      both length H and properly anchored. When None, both fall back
                      to length H-1 (within-window deltas only).
    base_loss: "mse" or "mae", used for both L_Y and L_D per the paper.
    """
    if base_loss == "mse":
        elementwise = lambda a, b: (a - b) ** 2
    elif base_loss == "mae":
        elementwise = lambda a, b: torch.abs(a - b)
    else:
        raise ValueError(f"Unsupported base_loss: {base_loss}")

    L_Y = torch.mean(elementwise(outputs, targets))

    D = compute_target_dependency(targets, last_input_step)
    D_hat = compute_prediction_dependency(outputs, last_input_step)

    L_D = torch.mean(elementwise(D_hat, D))

    with torch.no_grad():
        sign_mismatch = (torch.sign(D) != torch.sign(D_hat)).float()
        rho = torch.mean(sign_mismatch)

    loss = rho * L_Y + (1 - rho) * L_D
    assert loss == loss, "Loss Nan!"
    return loss
