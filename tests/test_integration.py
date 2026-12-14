import numpy as np
import pandas as pd
import pytest
import torch
from experiment import ROOT, METHODS, SCALE, Learner, evaluate, evaluation_data, metrics, pool


def test_financial_batch_and_metrics():
    x, action, reward, successor, terminal, regimes = pool()
    assert x.shape == (173, 20, 4, 6)
    assert not terminal.any()
    assert torch.equal(action, successor[..., -1].long())
    assert regimes.shape == (173, 20)
    assert reward.std().item() == pytest.approx(0.795, abs=.01)
    assert SCALE == 100
    df = pd.DataFrame(dict(nav=[0.9, 1.08], net=[-.1, .2], action=[1,1],
                           turnover=[1,0], regime=["bull","bear"]))
    score = metrics(df)
    assert score["drawdown"] == pytest.approx(.1)
    assert score["annual"] == pytest.approx(1.08**126 - 1)
    assert score["sharpe"] == pytest.approx(.05 / np.std([-.1,.2], ddof=1)*np.sqrt(252))
    assert np.isnan(score["sideways"])


def test_validation_replay():
    folder = ROOT / "pilot" / "0"
    validation = evaluation_data("2019","2022")
    for name, bonus in METHODS.items():
        history = pd.read_csv(folder/f"{name}.csv")
        assert len(history) == 100 and np.isfinite(history.values).all()
        if bonus is not None:
            assert ((history.js_gain*bonus + 1e-6) >= history.error_gap).all()
        agent = Learner(6, 0, bonus)
        agent.net.load_state_dict(torch.load(folder/f"{name}.pt", weights_only=True))
        replay = evaluate(agent.net, validation)
        logged = pd.read_csv(folder/f"{name}_validation.csv")
        assert len(logged) == 1007
        np.testing.assert_allclose(replay.nav, logged.nav)
        np.testing.assert_array_equal(replay.action, logged.action)
