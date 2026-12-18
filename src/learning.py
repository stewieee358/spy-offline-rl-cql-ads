"""Discrete CQL and the course project's first-order, block-based ADS."""
from copy import deepcopy
from dataclasses import dataclass
from math import log

import torch
from torch import Tensor, nn
from torch.func import functional_call


@dataclass(frozen=True)
class Batch:
    """Five blocks. Leading axes are block, decision date, trajectory.

    States have an additional feature axis. Regime has one label per date
    (0, 1 or 2), shared by all trajectories. Terminal excludes time limits.
    """
    state: Tensor
    action: Tensor
    reward: Tensor
    successor: Tensor
    terminal: Tensor
    regime: Tensor

    def __post_init__(self):
        b, d, n, _ = self.state.shape
        if b != 5 or self.successor.shape != self.state.shape:
            raise ValueError("Expected five matching state and successor blocks")
        if any(x.shape != (b, d, n) for x in (self.action, self.reward, self.terminal)):
            raise ValueError("Expected scalar fields per transition")
        if self.regime.shape != (b, d):
            raise ValueError("Expected one regime per block and date")


def schedule(block_count, updates, seed):
    """Indices into a pool of complete, distinct blocks. Independent of model RNG."""
    rng = torch.Generator().manual_seed(seed)
    if block_count < 5:
        raise ValueError("At least five complete blocks required")
    return torch.stack([torch.randperm(block_count, generator=rng)[:5]
                        for _ in range(updates)])


@torch.no_grad()
def targets(batch, target_net, gamma=0.99):
    future = target_net(batch.successor).amax(dim=-1)
    return batch.reward + gamma * future.masked_fill(batch.terminal, 0)


def losses(q, action, target, cql_weight=1.0):
    """Return total CQL loss and TD MSE, scaling only the conservative penalty."""
    logged = q.gather(-1, action.unsqueeze(-1)).squeeze(-1)
    mse = (logged - target).square().mean()
    penalty = (q.logsumexp(-1) - logged).mean()
    return mse + cql_weight * penalty, mse


def regime_distance(train, valid):
    """Jensen-Shannon divergence divided by ln(2), counting each date once."""
    def probabilities(labels):
        counts = torch.bincount(labels.flatten(), minlength=3).double() + 1e-8
        return counts / counts.sum()

    p, q = probabilities(train), probabilities(valid)
    m = (p + q) / 2
    return ((p * (p / m).log()).sum() + (q * (q / m).log()).sum()) / (2 * log(2))


@dataclass
class Candidate:
    inner: Tensor
    outer: Tensor
    error: Tensor
    distance: Tensor


def candidates(net, batch, target, inner_lr=0.001):
    """All five hypothetical updates start from the same unmodified weights."""
    params = dict(net.named_parameters())
    results = []
    for i in range(5):
        train = torch.arange(5, device=batch.state.device) != i
        inner, _ = losses(net(batch.state[train]), batch.action[train], target[train])
        # Treat the inner gradient as constant. The direct weight path remains
        # differentiable, so outer.backward() reaches the original parameters.
        grads = torch.autograd.grad(inner, tuple(params.values()), retain_graph=True)
        adapted = {name: w - inner_lr * g.detach()
                   for (name, w), g in zip(params.items(), grads)}
        q = functional_call(net, adapted, (batch.state[i],))
        outer, error = losses(q, batch.action[i], target[i])
        distance = regime_distance(batch.regime[train], batch.regime[i])
        results.append(Candidate(inner, outer, error.detach(), distance))
    return results


def select(options, bonus=0.0):
    errors = torch.stack([c.error for c in options])
    scores = errors / (errors.mean() + 1e-8)
    scores = scores + bonus * torch.stack([c.distance for c in options])
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite candidate scores")
    return int(scores.argmax())


class Learner:
    """bonus=None for standard CQL, 0 for simplified ADS, 1 for regime-aware ADS."""
    def __init__(self, features, seed, bonus=None, cql_weight=1.0):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(features, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
        self.target = deepcopy(self.net).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.0003)
        self.bonus = bonus
        self.cql_weight = float(cql_weight)
        self.steps = 0

    @torch.no_grad()
    def action(self, state):
        return self.net(state).argmax(-1)

    def step(self, batch, *, inner_lr=0.001, diagnostics=False):
        self.optimizer.zero_grad(set_to_none=True)
        target = targets(batch, self.target)
        # Same pre-update monitoring metrics for all three methods.
        with torch.set_grad_enabled(self.bonus is None):
            q = self.net(batch.state)
            logged = q.gather(-1, batch.action.unsqueeze(-1)).squeeze(-1)
            raw_penalty = (q.logsumexp(-1) - logged).mean()
            cql_weight = float(getattr(self, "cql_weight", 1.0))
            full, mse = losses(q, batch.action, target, cql_weight=cql_weight)
        objective = full
        weighted_penalty = cql_weight * raw_penalty
        row = dict(
            cql=float(full.detach()),
            td_mse=float(mse.detach()),
            cql_penalty_raw=float(raw_penalty.detach()),
            cql_penalty_weighted=float(weighted_penalty.detach()),
        )
        if self.bonus is not None:
            if cql_weight != 1.0:
                raise ValueError("ADS uses unit CQL weight for both inner and outer losses")
            options = candidates(self.net, batch, target, inner_lr=inner_lr)
            winner = select(options, self.bonus)
            choice = options[winner]
            errors = torch.stack([c.error for c in options])
            normalized = errors / (errors.mean() + 1e-8)
            divergence = torch.stack([c.distance for c in options])
            base = int(normalized.argmax())
            row.update(error_winner=base, norm_error=float(normalized[winner]),
                       error_gap=float(normalized[base] - normalized[winner]),
                       js_gain=float(divergence[winner] - divergence[base]),
                       error_span=float(normalized.max() - normalized.min()),
                       js_span=float(divergence.max() - divergence.min()))
            objective = 0.8 * choice.inner + 0.2 * choice.outer
            if diagnostics:
                params = tuple(self.net.parameters())
                def grad(loss):
                    gs = torch.autograd.grad(loss, params, retain_graph=True)
                    return torch.cat([g.flatten() for g in gs]).double()
                ref = grad(losses(self.net(batch.state), batch.action, target)[0])
                ads = grad(objective)
                norm = ref.norm() * ads.norm()
                delta = inner_lr * grad(choice.inner).norm()
                size = torch.nn.utils.parameters_to_vector(params).detach().double().norm()
                row.update(cosine=float(ads @ ref / norm) if norm else float('nan'),
                           grad_gap=float((ads-ref).norm()/(ref.norm()+1e-12)),
                           adaptation=float(delta), relative_step=float(delta/(size+1e-12)))
            row.update(block=winner, outer=float(choice.outer.detach()),
                       adapted_mse=float(choice.error), js=float(choice.distance))
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite training objective")
        objective.backward()
        if any(not torch.isfinite(p.grad).all() for p in self.net.parameters()):
            raise FloatingPointError("Nonfinite CQL gradient")
        self.optimizer.step()
        self.steps += 1
        if self.steps % 100 == 0:
            self.target.load_state_dict(self.net.state_dict())
        return dict(step=self.steps, objective=float(objective.detach()), **row)
