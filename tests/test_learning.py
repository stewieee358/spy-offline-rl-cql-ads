from copy import deepcopy
from dataclasses import replace
from math import log

import pytest
import torch
from torch import nn

from src.learning import Batch, Learner, candidates, losses, regime_distance, schedule, select, targets
from synthetic import toy_pool


torch.set_num_threads(1)


def sample():
    return Batch(*(x[:5] for x in toy_pool()))


def flat(tensors):
    return torch.cat([x.flatten() for x in tensors])


def test_cql_and_targets():
    q = torch.tensor([[0., log(3)], [log(3), 0.]], requires_grad=True)
    total, mse = losses(q, torch.tensor([0, 0]), torch.tensor([1., log(3)]))
    assert mse.item() == pytest.approx(0.5)
    assert total.item() == pytest.approx(0.5 + log(4) - log(3) / 2)
    b = sample()
    net = nn.Linear(6, 2)
    nn.init.zeros_(net.weight)
    net.bias.data.copy_(torch.tensor([2., 3.]))
    y = targets(b, net)
    assert not y.requires_grad
    assert b.terminal.any() and (~b.terminal).any()
    torch.testing.assert_close(y[b.terminal], b.reward[b.terminal])
    torch.testing.assert_close(y[~b.terminal], b.reward[~b.terminal] + 0.99 * 3)


def test_schedule_and_actual_partitions():
    draws = schedule(10, 12, seed=5)
    assert torch.equal(draws, schedule(10, 12, seed=5))
    assert all(ids.unique().numel() == 5 for ids in draws)
    with pytest.raises(ValueError):
        schedule(4, 1, seed=0)
    b = sample()
    b.state[..., 0] = torch.arange(100).view(5, 20, 1)
    agent = Learner(6, 0, 0)
    seen = []
    hook = agent.net.register_forward_pre_hook(
        lambda _, inputs: seen.append(inputs[0][..., 0].flatten().tolist()))
    candidates(agent.net, b, targets(b, agent.target))
    hook.remove()
    assert len(seen) == 10
    for i in range(5):
        train, valid = seen[2*i:2*i+2]
        assert len(train) == 320 and len(valid) == 80
        assert set(valid) == set(range(i * 20, (i + 1) * 20))
        assert set(train).isdisjoint(valid)
        assert set(train + valid) == set(range(100))


def test_distance_and_bonus_switch():
    a, b = torch.zeros(20, dtype=torch.long), torch.ones(20, dtype=torch.long)
    assert regime_distance(a, a) == 0
    assert 0.99 < regime_distance(a, b) <= 1
    assert regime_distance(a, b) == regime_distance(b, a)
    batch = sample()
    batch = replace(batch, regime=torch.stack([a, a, a, a, b]))
    batch.action.zero_()
    batch.reward.fill_(1)
    batch.reward[0] = 1.05
    net = nn.Linear(6, 2)
    nn.init.zeros_(net.weight)
    nn.init.zeros_(net.bias)
    batch.state.zero_()
    options = candidates(net, batch, batch.reward)
    assert select(options) == 0
    assert select(options, 1) == 4
    assert select([options[0]] * 5) == 0


def test_candidate_isolation_and_order():
    agent = Learner(6, 3, 0)
    batch = sample()
    agent.step(batch)  # include existing Adam moments and gradients
    snapshot = deepcopy(agent)
    original_grad = flat(p.grad for p in agent.net.parameters())
    y = targets(batch, agent.target)
    seen = []
    hook = agent.net.register_forward_pre_hook(
        lambda model, inputs: seen.append(flat(model.parameters()).detach().clone()))
    options = candidates(agent.net, batch, y)
    hook.remove()
    assert len(seen) == 10
    for start in seen[::2]:
        assert torch.equal(start, flat(snapshot.net.parameters()))
    reverse = Batch(*(x.flip(0) for x in vars(batch).values()))
    other = candidates(agent.net, reverse, y.flip(0))
    for left, right in zip(options, reversed(other)):
        torch.testing.assert_close(left.error, right.error)
    assert torch.equal(original_grad, flat(p.grad for p in agent.net.parameters()))
    for attr in ("net", "optimizer", "target"):
        torch.testing.assert_close(getattr(agent, attr).state_dict(),
                                   getattr(snapshot, attr).state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("bonus", [0, 1])
def test_real_gradient_includes_adapted_validation(bonus):
    b = sample()
    learner = Learner(6, 8, bonus)
    original = deepcopy(learner.net)
    y = targets(b, learner.target)
    row = learner.step(b)
    win = row["block"]
    train = torch.arange(5) != win
    # Independent first-order reference with a real SGD step on a separate copy.
    temp = deepcopy(original)
    opt = torch.optim.SGD(temp.parameters(), lr=0.001)
    inner, _ = losses(temp(b.state[train]), b.action[train], y[train])
    inner.backward()
    g_train = flat(p.grad for p in temp.parameters())
    opt.step()
    opt.zero_grad()
    outer, _ = losses(temp(b.state[win]), b.action[win], y[win])
    outer.backward()
    g_valid = flat(p.grad for p in temp.parameters())
    actual = flat(p.grad for p in learner.net.parameters())
    torch.testing.assert_close(actual, 0.8 * g_train + 0.2 * g_valid, atol=1e-7, rtol=1e-5)
    assert not torch.allclose(actual, 0.8 * g_train)
    full, _ = losses(original(b.state), b.action, y)
    full.backward()
    assert not torch.allclose(actual, flat(p.grad for p in original.parameters()))
    assert all(s["step"] == 1 for s in learner.optimizer.state.values())


def test_zero_bonus_equivalence_even_with_different_regimes():
    simple = Learner(6, seed=2, bonus=0)
    aware = Learner(6, seed=2, bonus=1)
    aware.bonus = 0
    pool = toy_pool()
    for ids in schedule(10, 5, 2):
        batch = Batch(*(x[ids] for x in pool))
        left = simple.step(batch)
        batch = replace(batch, regime=torch.zeros_like(batch.regime))
        right = aware.step(batch)
        for key in ("block", "objective", "outer", "adapted_mse"):
            assert left[key] == right[key]
        for a, b in zip(simple.net.parameters(), aware.net.parameters()):
            assert torch.equal(a.grad, b.grad) and torch.equal(a, b)
        torch.testing.assert_close(simple.optimizer.state_dict(), aware.optimizer.state_dict(),
                                   rtol=0, atol=0)


def test_standard_update_target_and_action():
    batch = sample()
    agent = Learner(6, 7)
    initial = flat(agent.target.parameters())
    for step in range(1, 101):
        row = agent.step(batch)
        assert row["objective"] == row["cql"]
        if step < 100:
            assert torch.equal(initial, flat(agent.target.parameters()))
    assert not torch.equal(initial, flat(agent.net.parameters()))
    assert torch.equal(flat(agent.net.parameters()), flat(agent.target.parameters()))
    assert torch.equal(agent.action(batch.state), agent.net(batch.state).argmax(-1))
