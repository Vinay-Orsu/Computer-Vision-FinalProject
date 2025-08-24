import math
from typing import Any, Dict, Iterable, Tuple, Callable, Optional

import torch
from torch.optim.optimizer import Optimizer

class RLion(Optimizer):
    """
    Refined Lion (RLion) optimizer.

    Update (per paper):
      c_t = beta1 * m_{t-1} + (1 - beta1) * g_t
      c_hat = c_t / (1 - beta1**t) if bias_correction else c_t
      u_t = (2/pi) * atan(alpha * c_hat) + weight_decay * theta_{t-1}
      theta_t = theta_{t-1} - lr * u_t
      m_t = beta2 * m_{t-1} + (1 - beta2) * g_t

    weight_decay here is the coupled L2 term (not decoupled).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        alpha: float = 1.0,
        weight_decay: float = 0.025,
        bias_correction: bool = True,
    ) -> None:
        """
        Initialize the RLion optimizer.

        Args:
            params (iterable): Parameters to optimize.
            "lr" (float): Learning rate.
            "betas" (tuple): Coefficients for computing running averages of gradient and its momentum.
            "alpha" (float): Scaling factor for the update direction.
            "weight_decay" (float): Coupled L2 weight decay.
            "bias_correction" (bool): Whether to use bias correction for c_t.
        """
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (isinstance(betas, (tuple, list)) and len(betas) == 2) or not all(0.0 <= b < 1.0 for b in betas):
            raise ValueError(f"Betas must be a 2-tuple with values in [0, 1). Got {betas}")
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0. Got {alpha}")

        defaults: Dict[str, Any] = {
            "lr": lr,
            "betas": tuple(betas),
            "alpha": float(alpha),
            "weight_decay": float(weight_decay),
            "bias_correction": bool(bias_correction),
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        """
        Performs a single optimization step.

        Args:
            closure (callable, optional): A closure that reevaluates the model and returns the loss.

        Returns:
            Optional[float]: The loss value if closure is provided, else None.
        """
        loss: Optional[float] = None
        if closure is not None:
            with torch.enable_grad():
                loss_val = closure()
            loss = float(loss_val) if loss_val is not None else None

        two_over_pi = 2.0 / math.pi

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            alpha: float = group["alpha"]
            wd: float = group["weight_decay"]
            use_bc: bool = group["bias_correction"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("RLion does not support sparse gradients.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    # m: momentum EMA of gradients
                    state["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # c: temporary buffer for c_t and the update direction (reused to avoid allocs)
                    state["c"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                state["step"] += 1
                t: int = state["step"]

                m = state["m"]
                c = state["c"]

                # c_t = beta1 * m_{t-1} + (1 - beta1) * g_t   (use m, not previous c)
                c.copy_(m).mul_(beta1).add_(grad, alpha=1.0 - beta1)

                # bias correction on c if requested (do it in-place to reuse c)
                if use_bc:
                    denom = 1.0 - math.pow(beta1, t)
                    # Safe since c is a temp buffer; no need to keep the uncorrected c
                    c.div_(denom)

                # u_t = (2/pi) * atan(alpha * c) + wd * theta_{t-1}
                # Reuse c as the update buffer to avoid extra allocations
                c.mul_(alpha).atan_().mul_(two_over_pi)
                if wd != 0.0:
                    c.add_(p, alpha=wd)

                # theta_t = theta_{t-1} - lr * u_t
                p.add_(c, alpha=-lr)

                # m_t = beta2 * m_{t-1} + (1 - beta2) * g_t
                m.mul_(beta2).add_(grad, alpha=1.0 - beta2)

        return loss

    def __repr__(self) -> str:
        """
        Returns a string representation of the RLion optimizer with its hyperparameters.
        """
        d = self.defaults
        return (
            f"{self.__class__.__name__}"
            f"(lr={d['lr']}, betas=({d['betas'][0]}, {d['betas'][1]}), "
            f"alpha={d['alpha']}, weight_decay={d['weight_decay']}, "
            f"bias_correction={d['bias_correction']})"
        )