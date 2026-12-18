import numpy as np
import pytest
import torch
from five_runs import FiveLearner, pool
from src.learning import Batch, Learner, losses, targets
from src.market import growth
from src.five import FILE, market, settle, simulate, dataset


def test_fractional_accounting():
    gross, pre, turn, end = settle(0.,.5,1.2,1.1)
    assert (gross,pre,turn,end) == pytest.approx((.9995*1.05,0,.5,55/105))
    gross, pre, turn, end = settle(end,.5,1.2,.8)
    assert pre == pytest.approx(66/116)
    assert turn == pytest.approx(8/116)
    assert gross == pytest.approx((116-.008)/105*.9)
    assert end == pytest.approx(4/9)
    assert settle(.25,.25,1.,1.) == pytest.approx((1,.25,0,.25))
    assert settle(.75,0.,1.,1.)[0] == pytest.approx(.99925)
    for old in [0,1]:
        for w in [0,1]:
            assert settle(old,w,.91,1.23)[0] == pytest.approx(growth(old,w,.91,1.23))
    with pytest.raises(ValueError):
        settle(0.,.3,1.,1.)


def test_replay_support_and_causality():
    dec,states = market("2005","2018")
    d = dataset(dec,states)
    with np.load(FILE) as saved:
        for k,v in d.items():
            np.testing.assert_array_equal(v,saved[k])
    np.testing.assert_array_equal(d["successor"][:-1],d["state"][1:])
    assert np.isfinite(d["reward"]).all()
    assert d["execution"].max() < np.datetime64("2019-01-01")
    for r in range(3):
        assert np.bincount(d["action"][:3460][d["regime"][:3460]==r].flatten(),minlength=5).min()>0
    for j in range(4):
        ids = iter(d["action"][:,j])
        replay = simulate((dec,states),lambda obs: next(ids))
        np.testing.assert_allclose(np.log1p(replay.net),d["reward"][:,j],atol=1e-8)
        np.testing.assert_allclose(replay.old,d["state"][:,j,-1],atol=1e-7)
    changed = dec.copy()
    changed.iloc[10,changed.columns.get_loc("day")] *= 1.4
    altered = dataset(changed,states)
    np.testing.assert_array_equal(altered["state"][:11],d["state"][:11])
    assert not np.array_equal(altered["reward"][10],d["reward"][10])


def test_five_action_loss_and_training():
    q = torch.zeros(1,5)
    total,_ = losses(q,torch.tensor([4]),torch.zeros(1))
    assert total.item()==pytest.approx(np.log(5))
    b = Batch(*(x[:5] for x in pool("original")[0]))
    a = FiveLearner(0)
    a.bonus = 0.
    c = FiveLearner(0)
    c.bonus = 0.
    assert a.net(b.state).shape == (5,20,4,5)
    assert torch.equal(a.net[2].weight,Learner(6,0).net[2].weight)
    torch.testing.assert_close(targets(b,a.target),b.reward+.99*a.target(b.successor).amax(-1))
    assert a.step(b)==c.step(b)
    for p,t in zip(a.net.parameters(),c.net.parameters()):
        assert torch.equal(p,t) and torch.equal(p.grad,t.grad)
    assert torch.all(a.net[-1].weight.grad.norm(dim=1)>0)


@pytest.mark.parametrize("bonus", [0., 1.])
def test_inner_step(bonus):
    b = Batch(*(x[:5] for x in pool("redesigned")[0]))
    reference = FiveLearner(0)
    reference.step(b)
    for rate in (0., 1e-7, .05):
        a, control = FiveLearner(0), FiveLearner(0)
        a.bonus = control.bonus = bonus
        row = a.step(b, inner_lr=rate, diagnostics=True)
        control.step(b, inner_lr=rate)
        for p, q in zip(a.net.parameters(), control.net.parameters()):
            assert torch.equal(p, q) and torch.equal(p.grad, q.grad)
        assert np.isfinite(list(row.values())).all()
        if rate < 1e-6:
            for p,q in zip(a.net.parameters(),reference.net.parameters()):
                torch.testing.assert_close(p.grad,q.grad,rtol=1e-5,atol=1e-7)
            assert row["grad_gap"] < 1e-5
            assert row["cosine"] == pytest.approx(1.)
        else:
            assert row["grad_gap"] > 1e-5 and row["adaptation"] > 0
