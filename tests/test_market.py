import json
import numpy as np
import pandas as pd
import pytest
from src.market import DATA, FEATURES, audit, dataset, features, growth, period, regimes, simulate, snapshot


def test_costs_and_gaps():
    assert growth(1, 1, 1., 1.) == 1
    assert growth(0, 0, 1.3, .6) == 1
    assert growth(0, 1, 1., 1., 0) == 1
    assert growth(1, 1, .8, 1.25) == pytest.approx(1)
    assert growth(0, 1, 1.1, 1.1) == pytest.approx(1.0989)
    assert growth(1, 0, .9, 1.5) == pytest.approx(.8991)
    with pytest.raises(ValueError):
        growth(0, 2, 1., 1.)
    p = pd.DataFrame(dict(Open=[99, 110, 108.9], Close=[100, 121, 200],
                          regime=1, **{k: 0. for k in FEATURES}),
                     index=pd.date_range("2020-01-01", periods=3))
    dec, _ = period(p, "2020", "2020", dict(mean=dict.fromkeys(FEATURES, 0), std=dict.fromkeys(FEATURES, 1)))
    sim = simulate(dec, np.array([[1, 1], [0, 0]]))
    np.testing.assert_allclose(sim.nav, [1.0989, 1.0989*.8991])


def test_causality_and_labels():
    assert list(regimes(np.array([-.051, -.05, .05, .051]))) == [0, 1, 1, 2]
    p = snapshot().loc[:"2022"]
    baseline = features(p)
    p.loc["2021":, ["Open", "Close"]] *= 1.5
    pd.testing.assert_frame_equal(features(p).loc[:"2020"], baseline.loc[:"2020"])
    assert baseline.index[0] == p.index[60]
    assert baseline.r60.iloc[0] == pytest.approx(p.Close.iloc[60]/p.Close.iloc[0]-1)


def test_fixed_dataset_and_boundaries():
    frame = features(snapshot().loc[:"2022"])
    scaler = json.loads((DATA / "scaler.json").read_text())
    assert scaler == frame.loc[:"2018", FEATURES].agg(["mean", "std"]).T.to_dict()
    dec, states = period(frame, "2005", "2018", scaler)
    val, _ = period(frame, "2019", "2022", scaler)
    assert dec.execution.max() < val.index.min() and val.execution.max().year == 2022
    arrays = dataset(dec, states)
    with np.load(DATA / "offline.npz") as saved:
        for key, values in arrays.items():
            np.testing.assert_array_equal(saved[key], values)
    assert arrays["timeout"][-1].all() and not arrays["timeout"][:-1].any()
    assert not arrays["terminal"].any()
    assert (arrays["state"][0, :, -1] == 0).all()
    np.testing.assert_array_equal(arrays["successor"][:-1], arrays["state"][1:])
    np.testing.assert_array_equal(arrays["successor"][..., -1], arrays["action"])
    for j in range(4):
        choices = np.repeat(arrays["action"][:, j, None], 2, axis=1)
        sim = simulate(dec, choices)
        np.testing.assert_allclose(np.log1p(sim.net), arrays["reward"][:, j], atol=1e-8)
    assert set(np.unique(arrays["action"])) == {0, 1}
    assert np.isfinite(states).all()


def test_session_audit():
    p = snapshot().iloc[:10]
    audit(p, p.index)
    with pytest.raises(ValueError):
        audit(p.iloc[1:], p.index)
    with pytest.raises(ValueError):
        audit(pd.concat([p, p]), p.index)
    with pytest.raises(ValueError):
        audit(p.assign(Open=0), p.index)
