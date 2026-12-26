"""consistency_loss.py - cross-order consistency loss for the V3 retrain (torch).

Both option orders are scored for every URL:
    order A = [legitimate, phishing]   -> slot logits z_a [B,2]
    order B = [phishing, legitimate]   -> slot logits z_b [B,2]
    y: [B] long, 0 = legitimate, 1 = phishing

    loss = 0.5 * (base(z_a, y) + base(z_b, 1 - y)) + lam * KL_sym(P_A || flip(P_B))

`1 - y` is the slot of the true class in order B. flip() maps order-B slot probabilities back to
canonical class order before comparing. `base` is pluggable: pass your RLCD/Brier loss
(callable(logits[B,2], target_slot[B]) -> scalar); the default is cross-entropy.

Usage inside the existing training step (build both orders with the SAME builder you use today):
    ids_a, mk_a = build_prompt_sequence(tok, url, [0, 1])
    ids_b, mk_b = build_prompt_sequence(tok, url, [1, 0])
    z_a = model(*batch_a); z_b = model(*batch_b)          # 2 forward passes per step (or one 2B batch)
    loss, logs = cross_order_loss(z_a, z_b, y, base_loss=your_loss, lam=0.5)

After training, inference uses ONE pass in the fixed order A. Accept that only if
position_gap(logits_a, logits_b) on the real-deep val set stays near your in-distribution 0.00246.

Run `python consistency_loss.py --selftest` on a machine with torch before using it.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def cross_order_loss(z_a: torch.Tensor, z_b: torch.Tensor, y: torch.Tensor,
                     base_loss: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
                     lam: float = 1.0, symmetric: bool = True) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    z_a, z_b = z_a.float(), z_b.float()
    y = y.long()
    if base_loss is None:
        base_loss = lambda z, t: F.cross_entropy(z, t)
    ce = 0.5 * (base_loss(z_a, y) + base_loss(z_b, 1 - y))
    la = F.log_softmax(z_a, dim=-1)
    lb = F.log_softmax(z_b, dim=-1).flip(-1)  # back to canonical [legit, phish]
    # F.kl_div(input=log q, target=log p) = KL(p || q)
    kl_ab = F.kl_div(lb, la, log_target=True, reduction="batchmean")
    kl_ba = F.kl_div(la, lb, log_target=True, reduction="batchmean")
    cons = 0.5 * (kl_ab + kl_ba) if symmetric else kl_ab
    return ce + lam * cons, {"ce": ce.detach(), "cons": cons.detach()}


def position_gap(z_a: torch.Tensor, z_b: torch.Tensor) -> float:
    """mean |P(phish | order A) - P(phish | order B)| (B slot logits are [phish, legit])."""
    pa = F.softmax(z_a.float(), -1)[:, 1]
    pb = F.softmax(z_b.float(), -1)[:, 0]
    return float((pa - pb).abs().mean())


def _selftest() -> None:
    torch.manual_seed(0)
    y = torch.randint(0, 2, (16,))
    z = torch.randn(16, 2, requires_grad=True)
    # perfectly consistent pair: order-B logits are the order-A logits with slots swapped
    loss, logs = cross_order_loss(z, z.detach().flip(-1), y, lam=1.0)
    assert float(logs["cons"]) < 1e-6, logs
    assert position_gap(z.detach(), z.detach().flip(-1)) < 1e-6
    # inconsistent pair -> positive penalty and gradients reach both orders
    z2 = torch.randn(16, 2, requires_grad=True)
    loss2, logs2 = cross_order_loss(z, z2, y, lam=1.0)
    assert float(logs2["cons"]) > 0
    loss2.backward()
    assert z.grad is not None and z2.grad is not None and torch.isfinite(z.grad).all()
    # reference value
    pa, pb = F.softmax(z.detach(), -1), F.softmax(z2.detach(), -1).flip(-1)
    ref = 0.5 * ((pa * (pa / pb).log()).sum(-1).mean() + (pb * (pb / pa).log()).sum(-1).mean())
    assert abs(float(ref) - float(logs2["cons"])) < 1e-5, (float(ref), float(logs2["cons"]))
    # custom base loss is used
    _, l3 = cross_order_loss(z.detach(), z.detach().flip(-1), y, base_loss=lambda zz, t: zz.sum() * 0 + 7.0)
    assert abs(float(l3["ce"]) - 7.0) < 1e-6
    print("consistency_loss selftest OK")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
