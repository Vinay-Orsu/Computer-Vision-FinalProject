import math
from typing import Any, Dict, Iterable, Tuple, Callable, Optional

import torch
from torch.optim.optimizer import Optimizer

class RLion(Optimizer):

    """
    Refined Lion optimizer with arctangent-based gradient clipping.
    
    RLion applies bounded gradient transformations using arctangent functions
    to provide more stable training than standard Lion. The key innovation is
    replacing sign-based updates with smooth arctangent clipping, which
    preserves gradient magnitude information while preventing explosive updates.

    #Update (per paper):
     #c_t = beta1 * m_{t-1} + (1 - beta1) * g_t
      #c_hat = c_t / (1 - beta1**t) if bias_correction else c_t
      #u_t = (2/pi) * atan(alpha * c_hat) + weight_decay * theta_{t-1}
      #theta_t = theta_{t-1} - lr * u_t
      #m_t = beta2 * m_{t-1} + (1 - beta2) * g_t

    The arctangent transformation bounds updates to [-2/pi, 2/pi] regardless of
    gradient magnitude, providing implicit gradient clipping without losing
    directional information. The alpha parameter controls the transition
    steepness around zero gradients.
    
    Args:
        params: Parameter groups or iterable of parameters to optimize
        lr: Learning rate (η). Controls overall step size magnitude.
        betas: Momentum coefficients (Beta1, Beta2). Beta1 for update direction,
               beta2 for exponential moving average state tracking.
        alpha: Arctangent scaling factor. Higher values create sharper
               transitions but may reduce stability. Range: 10-100.
        weight_decay: L2 regularization coefficient (λ). Applied as
                     coupled weight decay, not decoupled AdamW-style.
    """


    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        alpha: float = 50,
        weight_decay: float = 0.025,
    ) -> None:

         """
         Initialize RLion optimizer with hyperparameter validation.
        
        Args:
            params: Model parameters to optimize
            lr: Learning rate controls update magnitude
            betas: Momentum decay rates for direction and state tracking  
            alpha: Arctangent steepness parameter - controls gradient sensitivity
            weight_decay: L2 regularization strength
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
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
       """
       Execute one optimizer step with arctangent-bounded updates.
        
        Computes parameter updates using bias-corrected momentum and arctangent
        transformation for stable gradient scaling. Memory-efficient implementation
        reuses buffers to minimize allocation overhead during training.
        
        Args:
            closure: Optional loss computation function for algorithms requiring
                    multiple forward passes (e.g., line search methods)
                    
        Returns:
            Loss value from closure if provided, None otherwise
        """

        loss: Optional[float] = None
        if closure is not None:
            with torch.enable_grad():
                loss_val = closure()
            loss = float(loss_val) if loss_val is not None else None
        # Precompute arc tangent normalization constant for efficiency
        two_over_pi = 2.0 / math.pi

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            alpha: float = group["alpha"]
            wd: float = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("RLion does not support sparse gradients.")

                state = self.state[p
                # Initialize state buffers on first step
                if len(state) == 0:
                    state["step"] = 0
                    # Momentum buffer for exponential moving average of gradients
                    state["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Temporary buffer for c_t computation - reused to avoid allocations
                    state["c"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                state["step"] += 1
                t: int = state["step"]

                m = state["m"]
                c = state["c"]
                
                # Compute bias-corrected update direction using beta1 momentum
                # c_t = beta1 * m_{t-1} + (1 - beta1) * g_t
                c.copy_(m).mul_(beta1).add_(grad, alpha=1.0 - beta1)

                # Apply Adam-style bias correction to compensate for zero initialization
                # Critical for early training stability when momentum buffers are small
                denom = 1.0 - math.pow(beta1, t)
                # Safe since c is a temp buffer; no need to keep the uncorrected c
                c.div_(denom)

                # Apply arctangent transformation for bounded gradient scaling
                #u_t = (2/pi) * atan(alpha * c_hat) + weight_decay * theta_{t-1}
                # Reuse c buffer to minimize memory allocations in training loop
                c.mul_(alpha).atan_().mul_(two_over_pi)
                # Add L2 regularization term directly to update (coupled weight decay)
                if wd != 0.0:
                    c.add_(p, alpha=wd)

                # theta_t = theta_{t-1} - lr * u_t
                p.add_(c, alpha=-lr)

                # m_t = beta2 * m_{t-1} + (1 - beta2) * g_t
                m.mul_(beta2).add_(grad, alpha=1.0 - beta2)

        return loss

    def __repr__(self) -> str:
        """
        Return optimizer configuration string for debugging and logging.
        """
        d = self.defaults
        return (
            f"{self.__class__.__name__}"
            f"(lr={d['lr']}, betas=({d['betas'][0]}, {d['betas'][1]}), "
            f"alpha={d['alpha']}, weight_decay={d['weight_decay']}"
        )
