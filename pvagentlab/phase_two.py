"""Offline WP5 experiments and deterministic trace replay."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

from .isolation import Worker, verify as verify_isolation
from .oracle import Oracle
from .policy import ask, posterior
from .runner import schedule, score
from .science import generate_science, s1_fit, s2_fit


def feedback_map(task, seed, condition):
    order = np.arange(len(task.x))
    if condition == "F3":
        candidates = np.setdiff1d(order, task.initial)
        rng = np.random.default_rng([seed, *task.unit.encode()])
        order[candidates] = rng.permutation(candidates)
    return order


def science_fit(task, ids, values, display, config):
    x = task.x[ids, 0]
    if task.family == "S1":
        predicted = s1_fit(x, values, display[:, 0], config["s1"]["bounds"])
        return predicted, predicted, None
    settings = config["s2"]
    lo, hi = np.log(settings["pressure"])
    models, mechanism = s2_fit(np.exp(lo + (hi - lo) * x), values,
                               np.exp(lo + (hi - lo) * display[:, 0]), settings)
    return models[mechanism - 1], models[task.mechanism - 1], (mechanism, abs(models[0] - models[1]))


def execute(task, group, seed, condition, config, ask_worker, decider=None):
    permutation = feedback_map(task, seed, condition)
    oracle = Oracle(task.x, task.observed, task.initial, task.budget, condition != "F2",
                    feedback_values=task.observed[permutation])
    initial = oracle.initialize(task.initial)
    public_x = oracle.describe()["x"]
    available = set(range(len(task.x))) - set(task.initial)
    counts, rewards = [0] * 4, [0] * 4
    records = []
    ablation = group.startswith("C")
    shared = group != "G5" and group not in ("C00", "C01")
    dynamic = group in ("G6", "C01", "C11")
    teams = group in ("G5", "G6") or ablation
    visibility = []
    best_visible = max(task.utility(np.array([v for _, v in initial])))
    for turn in range(task.budget):
        started = time.monotonic()
        role = schedule("G6" if dynamic else "G5", turn, rewards, counts) if teams else 0
        prior = records if shared else [record for record in records if record["role"] == role]
        history = initial + [(record["id"], record["observed"]) for record in prior]
        cards = [record["card"] for record in prior if record["card"]][-4:]
        if group == "MF":
            known = [(i, v) for i, v in history if v is not None]
            ids, values = map(np.array, zip(*known))
            predictions, _, fit = science_fit(task, ids, values, task.x, config)
            values = fit[1] if fit else task.utility(predictions)
            rank = [int(i) for i in np.argsort(-values, kind="stable") if i in available]
            answer = {"rank": rank}
        else:
            answer = ask_worker(dict(x=public_x, group="G6" if ablation else group, role=role,
                                     history=history, cards=cards, left=task.budget - turn,
                                     seed=seed, target=task.target))
        decision = None
        if decider is not None and "prompt" in answer:
            if task.family == "S1":
                context = ("The feature is the bromide fraction x between 0 and 1. "
                           "The observation is a simulated band gap in eV. "
                           "A quadratic bowing curve describes the unknown composition dependence. ")
            elif task.family == "S2":
                context = ("The feature z is normalized log pressure, with pressure in bar equal to "
                           "exp(log(0.03) + z * log(1000)). Observations are simulated uptake "
                           "in arbitrary units at fixed temperature. The response follows either "
                           "a one-site or two-site Langmuir isotherm with unknown parameters. ")
            elif task.family == "P2":
                context = ("The five features are nominal Cs, FA, MA, Br and I fractions. "
                           "Observations are published power conversion efficiencies in percent. "
                           "Select a candidate with high efficiency. ")
            else:
                context = ""
            answer["prompt"] = context + answer["prompt"]
            decision = decider(answer, turn)
            proposal = decision["proposal"]
            if proposal not in answer["rank"]:
                raise ValueError("model proposal is outside the visible ranking")
        else:
            proposal = answer["default"] if "default" in answer else answer["rank"][0]
        conflict = proposal not in available
        candidate = next(i for i in answer["rank"] if i in available) if conflict else proposal
        available.remove(candidate)
        _, value = oracle.query([candidate])[0]
        counts[role] += 1
        if ablation:
            rewards[role] += int(not conflict)
        elif value is not None and task.utility(value) > best_visible:
            rewards[role] += 1
            best_visible = task.utility(value)
        card = (decision["card"].copy() if decision and decision["card"] and not conflict
                else dict(hypothesis="offline acquisition", direction="unknown")
                if decider is None and "default" in answer and not conflict else None)
        if card:
            card["evidence"] = [i for i, v in history if v is not None]
        visibility.append(history)
        record = dict(turn=turn + 1, role=role, proposal=proposal, id=candidate,
                            conflict=conflict, observed=value, left=oracle.status()["left"],
                            card=card, seconds=time.monotonic() - started)
        if decision:
            record.update(calls=decision["calls"], fallback=decision["fallback"],
                          prompt_hash=decision["prompt_hash"])
        records.append(record)

    seen = oracle.status()["seen"]
    known_ids = [i for i, v in seen.items() if v is not None]
    known_values = np.array([seen[i] for i in known_ids])
    display = np.concatenate([task.x, task.hold_x])
    mean, _ = posterior(task.x[known_ids], known_values, display)
    n = len(task.x)
    recommendation = int(task.utility(mean[:n]).argmax())
    chosen = oracle.submit(recommendation)
    for record in records:
        record["truth"] = float(task.truth[record["id"]])
    reference = task.utility(task.truth)
    metrics = score(reference, chosen, len(initial), task.budget, recommendation)
    metrics.update(recommended=float(task.truth[recommendation]),
                   best_queried_utility=float(max(reference[list(chosen)])),
                   conflict_rate=float(np.mean([r["conflict"] for r in records])))
    if len(task.hold_truth):
        metrics["rmse"] = rmse(mean[n:], task.hold_truth)
    if task.family in ("S1", "S2"):
        fitted, known_mechanism, fit = science_fit(task, known_ids, known_values, display, config)
        metrics["fit_rmse"] = rmse(fitted[n:], task.hold_truth)
        metrics["true_family_rmse"] = rmse(known_mechanism[n:], task.hold_truth)
        if fit:
            metrics["mechanism_correct"] = fit[0] == task.mechanism
            threshold = config["s2"]["detection_sigma"]
            separation = task.reference["separation_sigma"]
            metrics["first_discriminating_turn"] = next(
                (r["turn"] for r in records if separation[r["id"]] >= threshold), None)
    result = dict(task_id=task.name, unit=task.unit, family=task.family, split=task.split, group=group, seed=seed,
                feedback=condition, initial=initial, records=records, visible=visibility,
                feedback_map=permutation.tolist() if condition == "F3" else None,
                recommendation=recommendation, metrics=metrics, stopped=None,
                usage={"calls": 0, "tokens": 0, "estimated_cny": 0})
    if decider is not None:
        calls = [call for record in records for call in record.get("calls", [])]
        result["usage"] = dict(calls=len(calls),
                               tokens=sum(call["tokens_in"] + call["tokens_out"] for call in calls),
                               estimated_cny=sum(call["cost_cny"] for call in calls),
                               failures=sum(call["status"] != "ok" for call in calls),
                               truncations=sum(call.get("finish_reason") == "length" for call in calls),
                               fallbacks=sum(record.get("fallback", False) for record in records))
    return result


def rmse(predicted, observed):
    return float(np.sqrt(np.mean((predicted - observed)**2)))


def normalized_trace(trace):
    return dict(trace, records=[{k: v for k, v in row.items() if k != "seconds"}
                                for row in trace["records"]])


def verify_trace(task, trace, config):
    initial = [(idx, float(task.observed[idx])) for idx in task.initial]
    if trace["initial"] != [list(pair) for pair in initial] or len(trace["records"]) != task.budget:
        raise ValueError(f"Incorrect initialization or query count: {task.name}")
    ids = [row["id"] for row in trace["records"]]
    if len(set(ids) | set(task.initial)) != task.budget + len(task.initial):
        raise ValueError(f"Duplicate query: {task.name}")
    if trace["feedback"] == "F3":
        mapping = trace["feedback_map"]
        if (sorted(mapping) != list(range(len(task.x)))
                or any(mapping[i] != i for i in task.initial)):
            raise ValueError(f"Invalid fixed permutation: {task.name}")
    else:
        mapping = list(range(len(task.x)))
    for turn, (idx, row) in enumerate(zip(ids, trace["records"]), 1):
        observed = None if trace["feedback"] == "F2" else float(task.observed[mapping[idx]])
        if row["left"] != task.budget - turn or row["observed"] != observed:
            raise ValueError(f"Feedback or budget disagreement: {task.name}/{turn}")
    expected = execute(task, trace["group"], trace["seed"], trace["feedback"], config, ask)
    if json.loads(json.dumps(normalized_trace(expected))) != normalized_trace(trace):
        raise ValueError(f"Replay mismatch: {task.name}/{trace['group']}/{trace['seed']}/{trace['feedback']}")


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def save_task(folder, task):
    public = task.manifest() | {"candidates": task.x.tolist()}
    private = dict(truth=task.truth.tolist(), observed=task.observed.tolist(),
                   hold_x=task.hold_x.tolist(), hold_truth=task.hold_truth.tolist(),
                   reference=task.reference, mechanism=task.mechanism)
    write_json(folder / "public" / f"{task.name}.json", public)
    write_json(folder / "private" / f"{task.name}.json", private)


def build_jobs(batch, science, pv, seeds):
    subset = [task for task in science if task.unit in ("s1-00", "s2-00", "null-00-0")]
    if batch == "smoke":
        return list(product(subset, ["G3"], seeds[:1], ["F1", "F2", "F3"]))
    if batch == "pv":
        return list(product(pv, ["G1", "G2", "G3"], seeds, ["F1"]))
    if batch == "feedback":
        return list(product([t for t in science if t.family == "S2"],
                            ["AL", "G4"], seeds, ["F1", "F2", "F3"]))
    if batch == "collaboration":
        return list(product(subset, ["C00", "C01", "C10", "C11"], seeds, ["F1"]))
    jobs = list(product(science, ["G1", "G2", "G3", "G4", "G5", "G6"], seeds, ["F1"]))
    return jobs + list(product([t for t in science if t.family != "N"], ["MF"], seeds, ["F1"]))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        pool = row["task_id"] if row["family"] == "P2" else ""
        groups[(row["family"], row["split"], row["group"], row["feedback"], row["unit"], pool)].append(row)
    pooled = defaultdict(list)
    for family, split, group, feedback, unit, pool in groups:
        items = groups[(family, split, group, feedback, unit, pool)]
        measurements = [row["metrics"] for row in items]
        metrics = {key: float(np.mean([r[key] for r in measurements if r[key] is not None]))
                   for key in measurements[0] if any(r[key] is not None for r in measurements)}
        if family == "S2":
            by_seed = defaultdict(list)
            for row in items:
                by_seed[row["seed"]].append(row["metrics"]["mechanism_correct"])
            metrics["both_sides_correct"] = float(np.mean([len(v) == 2 and all(v) for v in by_seed.values()]))
        regular = [m["auc"] for m in measurements if not m["started_optimal"]]
        if regular:
            metrics["auc_excluding_initial_optimum"] = float(np.mean(regular))
        pooled[(family, split, group, feedback)].append(dict(unit=unit, pool=pool, **metrics))
    summaries = []
    for (family, split, group, feedback), units in sorted(pooled.items()):
        keys = set().union(*(unit.keys() for unit in units)) - {"unit", "pool"}
        metrics = {key: float(np.mean([unit[key] for unit in units if key in unit])) for key in sorted(keys)}
        pools = sorted({unit["pool"] for unit in units if unit["pool"]})
        summaries.append(dict(family=family, split=split, group=group, feedback=feedback,
                              independent_units=len({unit["unit"] for unit in units}),
                              task_pools=len(pools), metrics=metrics, units=units))
    contrasts = []
    for family, split in sorted({key[:2] for key in pooled}):
        arms = {(group, feedback): {(v["unit"], v["pool"]): v for v in units}
                for (f, s, group, feedback), units in pooled.items() if (f, s) == (family, split)}
        comparisons = {}
        for group in ("G1", "G2", "G4", "G5", "G6", "MF"):
            comparisons[f"{group}-G3"] = [((group, "F1"), 1), (("G3", "F1"), -1)]
        comparisons["G6-G4"] = [(("G6", "F1"), 1), (("G4", "F1"), -1)]
        for group in {group for group, _ in arms}:
            for feedback in ("F1", "F3"):
                comparisons[f"{group} {feedback}-F2"] = [((group, feedback), 1), ((group, "F2"), -1)]
        for label, weights in {
            "sharing": [-0.5, -0.5, 0.5, 0.5],
            "dynamic": [-0.5, 0.5, -0.5, 0.5],
            "interaction": [1, -1, -1, 1],
        }.items():
            comparisons[label] = [((f"C{arm}", "F1"), weight) for arm, weight in
                                  zip(("00", "01", "10", "11"), weights)]
        for label, terms in sorted(comparisons.items()):
            if not all(key in arms for key, _ in terms):
                continue
            common = set.intersection(*(set(arms[key]) for key, _ in terms))
            results = {}
            for metric in ("auc", "auc_excluding_initial_optimum", "regret", "rec_regret", "rmse",
                           "best_queried_utility", "mechanism_correct", "both_sides_correct", "conflict_rate"):
                differences_by_unit = defaultdict(list)
                for unit in sorted(common):
                    if all(metric in arms[key][unit] for key, _ in terms):
                        differences_by_unit[unit[0]].append(
                            sum(weight * arms[key][unit][metric] for key, weight in terms))
                differences = [float(np.mean(values)) for values in differences_by_unit.values()]
                if differences:
                    results[metric] = bootstrap(differences)
            contrasts.append(dict(family=family, split=split, contrast=label, metrics=results))
    return {"trajectories": len(rows), "summaries": summaries, "contrasts": contrasts}


def bootstrap(differences):
    n = len(differences)
    interval = None
    if n > 1:
        rng = np.random.default_rng(20261222)
        means = rng.choice(differences, size=(10000, n)).mean(axis=1)
        interval = np.quantile(means, [0.025, 0.975]).tolist()
    return dict(n=n, mean=float(np.mean(differences)), interval95=interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=["smoke", "main", "feedback", "collaboration", "pv"],
                        default="smoke")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/Perovskite_database_content_all_data.csv"))
    args = parser.parse_args()
    config_path = Path("configs/phase_two.json")
    config = json.loads(config_path.read_text())
    science = list(generate_science(config))
    batch_version = "v2" if args.batch in ("pv", "smoke") else "v1"
    folder = Path("runs", f"phase2-{args.batch}-{batch_version}")
    pv = []
    if args.batch == "pv":
        from .pv_replay import build_pv
        pv = build_pv(args.csv, folder, config["root_seed"], export=not args.replay)
    jobs = build_jobs(args.batch, science, pv, config["strategy_seeds"])
    if not jobs:
        raise ValueError("No eligible tasks")
    used = {task.name: task for task, *_ in jobs}
    names = [f"{task.name}-{group}-{seed}-{condition}.json" for task, group, seed, condition in jobs]

    if not args.replay:
        for name in ("public", "private", "traces"):
            (folder / name).mkdir(parents=True, exist_ok=True)
        fingerprint = hashlib.sha256(config_path.read_bytes())
        for module in sorted(Path("pvagentlab").glob("*.py")):
            fingerprint.update(module.read_bytes())
        stamp = folder / "fingerprint"
        if stamp.exists() and stamp.read_text() != fingerprint.hexdigest():
            raise ValueError(f"Configuration or implementation changed: archive {folder} before rerunning")
        stamp.write_text(fingerprint.hexdigest())
        write_json(folder / "manifest.json", [task.manifest() for task in used.values()])
        write_json(folder / "isolation.json", verify_isolation(args.csv))
        for task in used.values():
            save_task(folder, task)

    def run(pair):
        (task, group, seed, condition), name = pair
        target = folder / "traces" / name
        if not target.exists() and not args.replay:
            with Worker() as worker:
                trace = execute(task, group, seed, condition, config, worker.call)
            write_json(target, trace)
        trace = json.loads(target.read_text(encoding="utf-8"))
        if (trace["group"], trace["seed"], trace["feedback"]) != (group, seed, condition):
            raise ValueError(f"Unexpected trace condition in {target}")
        verify_trace(task, trace, config)
        return trace

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for index, trace in enumerate(pool.map(run, zip(jobs, names, strict=True)), 1):
            rows.append(trace)
            if index % 20 == 0 or index == len(jobs):
                print(f"{folder}: {index}/{len(jobs)} replayed", flush=True)
    write_json(folder / "summary.json", summarize(rows))


if __name__ == "__main__":
    main()
