"""Scientific development tasks and constrained, matched-prior references."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from .worlds import generate


@dataclass(frozen=True)
class Task:
    name: str
    family: str
    unit: str
    version: str
    fields: tuple
    x: np.ndarray
    truth: np.ndarray
    observed: np.ndarray
    initial: tuple
    budget: int
    hold_x: np.ndarray
    hold_truth: np.ndarray
    target: float | None = None
    split: str = "dev"
    mechanism: int | None = None
    reference: dict | None = None

    def utility(self, values):
        return values if self.target is None else -np.abs(values - self.target)

    def manifest(self):
        return dict(task_id=self.name, family=self.family, independent_unit=self.unit,
                    version=self.version, split=self.split, visible_fields=self.fields,
                    candidate_count=len(self.x), initial_ids=self.initial, budget=self.budget,
                    target=self.target, holdout_count=len(self.hold_truth))


def bandgap(x, iodine, bromine, bowing):
    return (1 - x) * iodine + x * bromine - bowing * x * (1 - x)


def langmuir(p, capacity, affinity):
    kp = np.multiply.outer(np.asarray(p), np.atleast_1d(affinity))
    return (kp / (1 + kp)) @ np.atleast_1d(capacity)


def s1_fit(x, y, display_x, bounds):
    """Exact bounded linear least squares over the box's faces."""
    def design(fraction):
        return np.column_stack((1 - fraction, fraction, -fraction * (1 - fraction)))

    matrix = design(x)
    limits = np.asarray(bounds)
    best = (np.inf, None)
    for face in product((-1, 0, 1), repeat=3):
        free = np.array(face) == -1
        fixed = ~free
        beta = np.zeros(3)
        beta[fixed] = limits[fixed, np.array(face)[fixed]]
        if free.any():
            beta[free] = np.linalg.lstsq(matrix[:, free], y - matrix @ beta, rcond=None)[0]
        if np.any(beta < limits[:, 0]) or np.any(beta > limits[:, 1]):
            continue
        loss = np.sum((matrix @ beta - y)**2)
        if loss < best[0]:
            best = loss, beta
    return design(display_x) @ best[1]


def s2_fit(p, y, prediction_p, settings):
    """Grid affinities and exact box-constrained capacity fits for each grid entry."""
    ks = np.geomspace(*settings["affinities"], settings["grid_points"])
    basis = p[:, None] * ks
    basis = basis / (1 + basis)
    dot = y @ basis
    gram = basis.T @ basis
    sq = gram.diagonal()
    limit = settings["capacity_max"]
    q = np.clip(dot / sq, 0, limit)
    rss_one = y @ y + sq * q**2 - 2 * dot * q
    first = int(rss_one.argmin())
    i, j = np.triu_indices(len(ks), 1)
    a, b, cross = sq[i], sq[j], gram[i, j]
    c, d = dot[i], dot[j]
    determinant = a * b - cross**2
    q1 = np.clip((b * c - cross * d) / determinant, 0, limit)
    q2 = np.clip((a * d - cross * c) / determinant, 0, limit)
    best = (np.inf, 0, 0., 0.)
    faces = [(q1, q2)]
    for edge in [0., limit]:
        faces.extend([(np.full_like(a, edge), np.clip((d - cross * edge) / b, 0, limit)),
                      (np.clip((c - cross * edge) / a, 0, limit), np.full_like(b, edge))])
    for left, right in faces:
        rss = y @ y + a * left**2 + b * right**2 + 2 * cross * left * right - 2 * (c * left + d * right)
        at = int(rss.argmin())
        if rss[at] < best[0]:
            best = rss[at], at, left[at], right[at]
    rss_two, at, q1, q2 = best
    predictions = np.stack([langmuir(prediction_p, q[first], ks[first]),
                            langmuir(prediction_p, [q1, q2], ks[[i[at], j[at]]])])
    # Known Gaussian variance, with the two/four-parameter information penalty.
    criteria = np.maximum([rss_one[first], rss_two], 0) / settings["noise"]**2
    criteria += np.array([2, 4]) * np.log(len(y))
    return predictions, int(criteria.argmin()) + 1


def generate_science(config):
    n, m, h, budget = (config[k] for k in ("size", "initial", "holdout", "additional"))
    version = config["version"]
    s1, s2 = config["s1"], config["s2"]
    bounds = np.asarray(s1["bounds"])
    lo, hi = s1["x_range"]
    for i in range(s1["count"]):
        rng = np.random.default_rng([config["root_seed"], 1, i])
        x = rng.permutation(np.linspace(lo, hi, n))
        hold = lo + (np.arange(h) + 0.37) * (hi - lo) / h
        parameters = rng.uniform(bounds[:, 0], bounds[:, 1])
        truth = bandgap(x, *parameters)
        optimum = int(np.argmin(abs(truth - s1["target"])))
        initial = tuple(map(int, rng.choice(np.delete(np.arange(n), optimum), m, replace=False)))
        name = f"s1-{i:02d}"
        observed = truth + rng.normal(0, s1["noise"], n)
        yield Task(name, "S1", name, version, ("Br_fraction",), x[:, None], truth,
                   observed, initial, budget, hold[:, None], bandgap(hold, *parameters),
                   target=s1["target"], reference={"parameters": parameters.tolist()})

    lo, hi = np.log(s2["pressure"])
    to_pressure = lambda x: np.exp(lo + (hi - lo) * x)
    for i in range(s2["pairs"]):
        rng = np.random.default_rng([config["root_seed"], 2, i])
        x = rng.permutation(np.linspace(0, 1, n))
        hold = (np.arange(h) + 0.37) / h
        p = to_pressure(x)
        q1, q2, k1, k2 = rng.uniform([0.75, 2.2, 1.25, 0.06], [1.15, 3.0, 2.2, 0.13])
        slope = q1 * k1 + q2 * k2
        k0 = (q1 * k1**2 + q2 * k2**2) / slope
        q0 = slope / k0
        parameters = [([q0], [k0]), ([q1, q2], [k1, k2])]
        truths = [langmuir(p, q, k) for q, k in parameters]
        initial = tuple(map(int, rng.choice(np.flatnonzero(p <= s2["initial_max"]), m, replace=False)))
        sigma = s2["noise"]
        separation = abs(truths[0] - truths[1]) / sigma
        if (np.linalg.norm(separation[list(initial)]) > s2["initial_distance_sigma"]
                or max(separation) < s2["separation_sigma"]):
            raise ValueError(f"S2 pair {i} failed separation criteria")
        if any(np.argmax(truth) in initial for truth in truths):
            raise ValueError(f"S2 pair {i} starts at optimum")
        noise = rng.normal(0, sigma, n)
        unit = f"s2-{i:02d}"
        for side, (q, k) in enumerate(parameters, 1):
            truth = truths[side - 1]
            reference = dict(capacity=q, affinity=k, separation_sigma=separation.tolist(),
                             pressure_bar=p.tolist())
            yield Task(f"{unit}-{side}", "S2", unit, version, ("normalized_log_pressure",),
                       x[:, None], truth, truth + noise, initial, budget, hold[:, None],
                       langmuir(to_pressure(hold), q, k), mechanism=side, reference=reference)

    null_config = dict(config, split="dev", dimensions=[2, 3, 4, 5],
                       counts={"null": config["n_count"]})
    for world in generate(null_config):
        fields = tuple(f"coordinate_{i + 1}" for i in range(world.x.shape[1]))
        yield Task(world.name, "N", world.name, version, fields, world.x, world.y, world.y,
                   world.initial, budget, world.hold_x, world.hold_y)
