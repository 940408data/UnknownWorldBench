"""Stateless policy code. Only this file and the JSON request enter the worker."""
import json
import math
import os
import socket
import sys
from pathlib import Path

import numpy as np


def distance(x, y):
    return np.linalg.norm(x[:, None] - y, axis=-1)


def kernel(r, scale):
    u = np.sqrt(5) * r / scale
    return (1 + u + u**2 / 3) * np.exp(-u)


def posterior(x, y, candidates):
    """Matérn 5/2 GP with empirical marginal-likelihood length selection."""
    spread = max(y.std(), 1e-5)
    target = (y - y.mean()) / spread
    distances = distance(x, x)
    models = []
    for scale in [0.16, 0.32, 0.65, 1.3, 2.6]:
        chol = np.linalg.cholesky(kernel(distances, scale) + np.eye(len(x)) * 1e-6)
        alpha = np.linalg.solve(chol, target)
        loss = alpha @ alpha / 2 + np.log(np.diag(chol)).sum()
        models.append((loss, scale, chol, alpha))
    _, scale, chol, alpha = min(models, key=lambda item: item[0])
    weights = np.linalg.solve(chol, kernel(distance(x, candidates), scale))
    mean = weights.T @ alpha * spread + y.mean()
    sd = np.sqrt(np.maximum(1 - (weights**2).sum(axis=0), 1e-12)) * spread
    return mean, sd


def expected_improvement(mean, sd, best):
    improvement = mean - best
    z = improvement / sd
    cdf = np.array([0.5 * math.erfc(-t / math.sqrt(2)) for t in z])
    return improvement * cdf + sd * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)


def ask(request):
    x = np.asarray(request["x"])
    obs = request["history"]
    known = {i: y for i, y in obs if y is not None}
    ids = list(known)
    y = np.array(list(known.values()))
    goal_value = request.get("target")
    if goal_value is not None:
        y = -abs(y - goal_value)
    seen = [i for i, _ in obs]
    available = np.setdiff1d(np.arange(len(x)), seen)
    rng = np.random.default_rng([request["seed"], len(seen), request["role"]])
    rng.shuffle(available)
    group = request["group"]
    if group == "G1":
        return {"rank": available.tolist()}
    if group == "G2":
        scores = distance(x[available], x[seen]).min(axis=1)
        return {"rank": available[np.argsort(-scores)].tolist()}
    mean, sd = posterior(x[ids], y, x[available])
    ei = expected_improvement(mean, sd, y.max())
    if group in ("G3", "AL"):
        scores = ei if group == "G3" else sd
        return {"rank": available[np.argsort(-scores)].tolist()}

    # The same four acquisition tools are available to every model role.
    criteria = [ei, mean, sd, mean + 1.8 * sd]
    rank = []
    for position in range(min(3, len(available))):
        for values in criteria:
            index = int(np.argsort(-values)[position])
            if index not in rank:
                rank.append(index)
    rank.extend(i for i in range(len(available)) if i not in rank)
    mapping = {letter: int(available[j]) for letter, j in zip("ABCDEFGHIJ", rank)}
    options = [[letter, *x[available[j]].round(3).tolist(),
                round(float(mean[j]), 4), round(float(sd[j]), 4)]
               for letter, j in zip(mapping, rank)]
    history = [[i, *x[i].round(3).tolist(), None if v is None else round(v, 4)]
               for i, v in obs]
    role = request["role"]
    roles = ["test a mechanism", "check uncertainty", "fit the trend", "optimize and explore"]
    goal = "balance exploration and exploitation" if group == "G4" else roles[role]
    objective = ("Maximize a hidden response. " if goal_value is None else
                 f"Match the observed band gap to {goal_value} eV. GP means use negative absolute error. ")
    prompt = (objective + f"Choose one NEW letter A through {next(reversed(mapping))}. "
              "History rows [id, features..., observed y], null means no feedback. "
              "Options [letter, features..., GP mean, GP sd]. Cards are conjectures. "
              "Reply only JSON {\"choice\":\"A\",\"hypothesis\":\"short testable trend\","
              "\"direction\":\"up/down\"}. "
              + json.dumps(dict(role=goal, remaining=request["left"], history=history,
                                options=options, cards=request["cards"]), separators=(",", ":")))
    default = int(available[np.argmax(criteria[role])])
    return {"rank": available[rank].tolist(), "prompt": prompt, "default": default,
            "mapping": mapping}


def isolation_check(paths):
    blocked = {}
    for name, path in paths.items():
        try:
            with Path(path).open("rb") as stream:
                stream.read(1)
            blocked[name] = False
        except OSError:
            blocked[name] = True
    try:
        with socket.create_connection(("192.0.2.1", 443), timeout=1):
            blocked["network"] = False
    except OSError as error:
        blocked["network"] = error.errno in (101, 113)
    blocked["no_api_key"] = "DASHSCOPE_API_KEY" not in os.environ
    blocked["non_root"] = os.getuid() != 0
    return blocked


if __name__ == "__main__":
    for line in sys.stdin:
        request = json.loads(line)
        response = isolation_check(request["probe"]) if "probe" in request else ask(request)
        print(json.dumps(response), flush=True)
