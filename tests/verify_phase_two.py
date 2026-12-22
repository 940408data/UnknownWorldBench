"""Independently audit archived WP5 trajectories against regenerated task data."""
from collections import Counter
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pvagentlab.science import generate_science
from pvagentlab.pv_replay import build_pv


def audit_trace(task, run):
    initial = list(task.initial)
    assert run["initial"] == [[i, float(task.observed[i])] for i in initial]
    assert len(run["records"]) == task.budget
    permutation = list(range(len(task.x)))
    if run["feedback"] == "F3":
        remaining = np.array([i for i in permutation if i not in initial])
        rng = np.random.default_rng([run["seed"], *task.unit.encode()])
        for key, value in zip(remaining, rng.permutation(remaining), strict=True):
            permutation[int(key)] = int(value)
        assert run["feedback_map"] == permutation
    seen = set(initial)
    history = [(i, float(task.observed[i])) for i in initial]
    role_records = []
    for turn, row in enumerate(run["records"], 1):
        i = row["id"]
        assert 0 <= i < len(task.x) and i not in seen
        assert row["turn"] == turn and row["left"] == task.budget - turn
        assert row["truth"] == float(task.truth[i])
        value = None if run["feedback"] == "F2" else float(task.observed[permutation[i]])
        assert row["observed"] == value
        shared = run["group"] not in ("G5", "C00", "C01")
        expected = history if shared else history[:len(initial)] + [
            (entry["id"], entry["observed"]) for entry in role_records if entry["role"] == row["role"]]
        assert run["visible"][turn - 1] == [list(pair) for pair in expected]
        seen.add(i)
        history.append((i, value))
        role_records.append(row)
    selected = initial + [row["id"] for row in run["records"]]
    utility = task.utility(task.truth)
    top = float(np.max(utility))
    start = float(max(utility[initial]))
    best = np.maximum.accumulate(utility[selected])
    auc = 1.0 if top == start else float(np.mean((best[len(initial):] - start) / (top - start)))
    assert np.isclose(run["metrics"]["auc"], auc, atol=1e-12)
    assert np.isclose(run["metrics"]["regret"], top - best[-1], atol=1e-12)
    assert np.isclose(run["metrics"]["rec_regret"], top - utility[run["recommendation"]], atol=1e-12)


def main():
    config = json.loads(Path("configs/phase_two.json").read_text(encoding="utf-8"))
    tasks = {task.name: task for task in generate_science(config)}
    source = Path("data/raw/Perovskite_database_content_all_data.csv")
    pv = build_pv(source, Path("runs/phase2-pv-v2"), config["root_seed"], export=False)
    tasks.update({task.name: task for task in pv})
    private = Path("runs/phase2-pv-v2/private")
    with (private / "pv_provenance.csv").open(encoding="utf-8-sig", newline="") as file:
        provenance = list(csv.DictReader(file))
    with (private / "pv_labels.csv").open(encoding="utf-8-sig", newline="") as file:
        labels = list(csv.DictReader(file))
    with (private / "pv_exclusions.csv").open(encoding="utf-8-sig", newline="") as file:
        exclusions = list(csv.DictReader(file))
    included = {int(row["line"]): row for row in provenance}
    excluded = {int(row["line"]) for row in exclusions}
    assert len(included) == len(provenance) and len(excluded) == len(exclusions)
    assert not (set(included) & excluded)
    responses = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as file:
        for line, raw in enumerate(csv.DictReader(file), 2):
            assert line in included or line in excluded
            if line in included:
                row = included[line]
                assert raw["Ref_ID"] == row["ref_id"]
                assert raw["Ref_DOI_number"].strip().lower().removeprefix("https://doi.org/") == row["doi"]
                responses[(row["task"], int(row["candidate"]))].append(float(raw["JV_default_PCE"]))
    for row in labels:
        values = responses[(row["task"], int(row["candidate"]))]
        assert len(values) == int(row["n"])
        assert np.isclose(statistics.median(values), float(row["pce"]))
        assert np.isclose(max(values) - min(values), float(row["pce_range"]))
    splits = defaultdict(set)
    for row in provenance:
        splits[row["group"]].add(row["split"])
    assert all(len(value) == 1 for value in splits.values())
    folders = ["phase2-smoke-v2", "phase2-main-v1", "phase2-feedback-v1",
               "phase2-collaboration-v1", "phase2-pv-v2"]
    folders.extend(path.name for path in sorted(Path("runs").glob("phase2-live-*-v2"))
                   if (path / "summary.json").exists())
    counts = Counter()
    for folder in folders:
        for path in sorted((Path("runs") / folder / "traces").glob("*.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            audit_trace(tasks[run["task_id"]], run)
            counts[folder] += 1
    print(json.dumps(dict(verified=dict(counts), total=sum(counts.values()),
                          pv_rows=len(provenance), pv_exclusions=len(exclusions),
                          pv_labels=len(labels)), indent=2))


if __name__ == "__main__":
    main()
