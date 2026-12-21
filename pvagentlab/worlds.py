"""Seeded, finite, development-only worlds. No world metadata is sent to policies."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class World:
    name: str
    family: str
    pair: str
    x: np.ndarray
    y: np.ndarray
    initial: tuple
    hold_x: np.ndarray
    hold_y: np.ndarray


def generate(config):
    if config["split"] != "dev":
        raise ValueError("This generator is only for development")
    n, m = config["size"], config["initial"]
    if m < 1 or config["additional"] < 1 or n < m + config["additional"]:
        raise ValueError("Invalid budget")
    for kind, count in config["counts"].items():
        for i in range(count):
            d = config["dimensions"][i % len(config["dimensions"])]
            seeds = np.random.SeedSequence([20261221, *kind.encode(), i]).spawn(4)
            points, parameters, labels, order = map(np.random.default_rng, seeds)
            x = points.uniform(size=(n + 64, d))
            initial = tuple(map(int, order.choice(n, m, replace=False)))
            center = parameters.uniform(0.2, 0.8, d)
            rotation, _ = np.linalg.qr(parameters.normal(size=(d, d)))
            z = (x - center) @ rotation
            base = 1 - (z**2 @ np.geomspace(0.25, 2, d))
            name = f"{kind}-{i:02d}"
            pair = ""
            if kind == "quadratic":
                values = [base]
            elif kind == "peaks":
                centers = parameters.uniform(size=(3, d))
                distance = ((x[:, None] - centers) ** 2).sum(axis=2)
                values = [np.exp(-distance * [8, 15, 23]) @ [1, 0.8, 0.7]
                          + 0.3 * x[:, 0] * x[:, 1]]
            elif kind == "gate":
                rule = np.where(x[:, 0] > center[0], x[:, 1], 1 - x[:, 1])
                values = [rule + 0.2 * base]
            elif kind == "null":
                values = [labels.random(len(x))]
            elif kind == "pair":
                pair = name
                x[list(initial), -1] = 0
                common = 1 - ((x[:, :-1] - center[:-1]) ** 2).mean(axis=1)
                slope = parameters.uniform(0.65, 1.15)
                values = [common + sign * slope * x[:, -1] for sign in (-1, 1)]
                if values[0][:n].argmax() == values[1][:n].argmax():
                    raise ValueError("Indistinguishable optimum")
            else:
                raise ValueError(kind)
            for side, y in enumerate(values):
                if not np.isfinite(y).all() or len(np.unique(x, axis=0)) != len(x):
                    raise ValueError("Invalid world")
                yield World(f"{name}-{side}", kind, pair, x[:n].copy(), y[:n].copy(),
                            initial, x[n:].copy(), y[n:].copy())


def null_check(repeats=10000, seed=670):
    rng = np.random.default_rng(seed)
    maxima, errors = [], []
    for _ in range(repeats):
        labels = rng.random(128)
        selected = rng.choice(128, 25, replace=False)
        maxima.append(labels[selected].max())
        errors.append(np.mean((labels - 0.5) ** 2))
    expected = 25 / 26
    se = np.sqrt(25 / (26**2 * 27 * repeats))
    return dict(repeats=repeats, observed=float(np.mean(maxima)), expected=expected,
                mse=float(np.mean(errors)), tolerance=float(4 * se),
                passed=bool(abs(np.mean(maxima) - expected) < 4 * se))
