"""Stage 2 smoke run. Generated tensors only, no financial data."""
import csv
from pathlib import Path

import torch
from matplotlib.figure import Figure

from src.learning import Batch, Learner, schedule


def toy_pool(seed=42):
    rng = torch.Generator().manual_seed(seed)
    shape = (10, 20, 4)
    state = torch.randn(*shape, 6, generator=rng)
    action = torch.randint(2, shape, generator=rng)
    state[..., -1] = torch.randint(2, shape, generator=rng)
    successor = torch.randn(*shape, 6, generator=rng)
    successor[..., -1] = action
    reward = 0.1 * (2 * action - 1) * state[..., 0]
    terminal = torch.rand(shape, generator=rng) < 0.1
    regime = (torch.arange(10) % 3)[:, None].expand(-1, 20)
    return state, action, reward, successor, terminal, regime


def save_curves(histories, folder, title):
    folder.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(9, 7), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    for index, (name, rows) in enumerate(histories.items()):
        with (folder / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        for ax, key, label in zip(axes, ("objective", "cql", "td_mse"),
                                  ("Update objective", "Full batch CQL", "Full batch TD MSE")):
            ax.plot([r["step"] for r in rows], [r[key] for r in rows],
                    label=name.replace("_", " "), lw=1.1, marker=("o", "s", "^")[index],
                    markersize=4, markevery=(index * 3, 9))
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Optimizer updates")
    fig.suptitle(title)
    fig.savefig(folder / "losses.png", dpi=140)


def main():
    torch.set_num_threads(1)
    pool = toy_pool()
    draws = schedule(10, 120, seed=0)
    histories = {}
    for name, bonus in [("CQL", None), ("ADS", 0), ("Regime_ADS", 1)]:
        learner = Learner(6, seed=0, bonus=bonus)
        rows = [learner.step(Batch(*(x[ids] for x in pool))) for ids in draws]
        histories[name] = rows
        print(name, "mean full CQL first/last 20",
              *(sum(r["cql"] for r in window) / 20 for window in (rows[:20], rows[-20:])))
    print("Different held-out choices", sum(a["block"] != b["block"] for a, b in
                                           zip(histories["ADS"], histories["Regime_ADS"])))
    save_curves(histories, Path("artifacts/synthetic"), "Synthetic smoke test | seed 0")


if __name__ == "__main__":
    main()
