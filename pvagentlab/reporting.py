"""Replay every private trajectory before producing shareable development summaries."""
import argparse
from collections import defaultdict
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
import shutil
import sqlite3
import statistics

import numpy as np

from .audit import write
from .broker import MODEL_RATES
from .policy import posterior
from .runner import score, visible, schedule
from .worlds import generate, null_check


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_trace(world, run, config):
    m, budget = config["initial"], config["additional"]
    records = run["records"]
    require(run["initial"] == [[i, world.y[i]] for i in world.initial], "initial mismatch")
    require(not run["stopped"] and len(records) == budget, "incomplete")
    chosen = list(world.initial)
    counts, rewards = [0] * 4, [0.0] * 4
    best = max(world.y[chosen])
    for turn, row in enumerate(records):
        role = schedule(run["group"], turn, rewards, counts)
        require(role == row["agent"], "unexpected scheduling decision")
        hist, _ = visible(run["group"], run["initial"], records[:turn], role)
        require(row["visible"] == [i for i, _ in hist], "visibility error")
        if row["card"]:
            require(row["card"]["evidence"] == [i for i,v in hist if v is not None],
                    "invalid evidence")
        i = row["id"]
        require(0 <= i < len(world.x) and i not in chosen, "invalid query")
        require(row["turn"] == turn+1 and row["left"] == budget-turn-1, "budget error")
        require(row["value"] == (world.y[i] if run["feedback"] else None), "label error")
        chosen.append(i)
        counts[role] += 1
        if run["feedback"] and world.y[i] > best:
            rewards[role] += 1
            best = world.y[i]
    result = score(world.y, chosen, m, budget, run["recommendation"])
    require(all(np.isclose(v,run["metrics"][k]) for k,v in result.items()), "score mismatch")
    known = chosen if run["feedback"] else chosen[:m]
    predicted, _ = posterior(world.x[known], world.y[known], world.x)
    result["gp_recommendation_value"] = float(world.y[int(predicted.argmax())])
    mu, _ = posterior(world.x[known], world.y[known], world.hold_x)
    result["rmse"] = float(np.sqrt(np.mean((mu - world.hold_y)**2)))
    require(np.isclose(result["rmse"], run["metrics"]["rmse"]), "prediction mismatch")
    return result


AGENT_GROUPS = ("G4", "G5", "G6")


def extract(folder, config, worlds, diagnostic=False, mock=False, ranked=False, model=None):
    groups = ["AL","G4"] if diagnostic else [f"G{i}" for i in range(1,7)]
    if ranked:
        groups = ["G5"]
    if model:
        groups = AGENT_GROUPS
    expected = {(w.name,s,g,f) for w in worlds.values() if not diagnostic or w.pair
                for s in config["strategy_seeds"] for g in groups
                for f in ([True,False] if diagnostic else [True])}
    results = []
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        w = worlds[r["world"]]
        expected.remove((w.name,r["seed"],r["group"],r["feedback"]))
        metrics = verify_trace(w, r, config)
        tool_reserves = 0
        if ranked:
            used = set(w.initial)
            for event in r["records"]:
                order = event["reserves"] or []
                first_free = next((i for i in order if i not in used), None)
                if first_free is None:
                    tool_reserves += 1
                else:
                    require(event["id"] == first_free, "blind reserve order mismatch")
                used.add(event["id"])
        calls = [c for event in r["records"] for c in event["calls"]]
        if r["group"] in AGENT_GROUPS and not mock:
            requested = model or "qwen-flash"
            require(r["model"] == requested and len(calls) >= config["additional"],
                    f"missing live calls for {requested}")
            if model:
                for call in calls:
                    require(call.get("reasoning_tokens") in (0, None),
                            f"unexpected thinking tokens in {path.name}")
        else:
            require(not calls, "unexpected model calls")
        results.append(dict(mode=folder.name, world=w.name, unit=w.pair or w.name,
                            family=w.family, group=r["group"], seed=r["seed"], model=r["model"],
                            feedback=r["feedback"], commit=r["commit"], **metrics,
                            sign_correct=r["metrics"].get("sign_correct",""),
                            coverage90=r["metrics"]["coverage90"], seconds=r["seconds"],
                            calls=len(calls), failures=sum(c["status"] != "ok" for c in calls),
                            tokens_in=sum(c["tokens_in"] for c in calls),
                            tokens_out=sum(c["tokens_out"] for c in calls),
                            cost=sum(c["cost_cny"] for c in calls),
                            fallback=sum(a["fallback"] for a in r["records"]),
                            conflicts=sum(a["proposed"] != a["id"] for a in r["records"]),
                            outside_ranked_list=tool_reserves if ranked else "",
                            trace=",".join(str(a["id"]) for a in r["records"])))
        if model:
            results[-1].update(
                response_models="|".join(sorted({c["model"] for c in calls if c["status"] == "ok"})),
                output_limit_hits=sum(c.get("finish_reason") == "length" for c in calls),
                format_errors=sum(bool(c.get("format_error")) for c in calls),
                call_seconds=sum(c["latency"] for c in calls))
    require(not expected, f"missing {len(expected)} traces")
    return results


def values(rows, key):
    units = defaultdict(list)
    for r in rows:
        units[r["unit"]].append(r[key])
    return {k:statistics.mean(v) for k,v in units.items()}


def average(rows, key):
    return statistics.mean(values(rows, key).values())


def paired_auc(left, right):
    left_units, right_units = values(left, "auc"), values(right, "auc")
    require(left_units.keys() == right_units.keys(), "unpaired evaluation units")
    differences = np.array([left_units[key] - right_units[key] for key in sorted(left_units)])
    samples = np.random.default_rng(701).choice(
        differences, (10000, len(differences))).mean(axis=1)
    return dict(delta=float(differences.mean()),
                ci=np.quantile(samples, [.025, .975]).tolist(),
                wins=int(sum(differences > 1e-10)),
                ties=int(sum(abs(differences) <= 1e-10)),
                losses=int(sum(differences < -1e-10)))


def report_model_comparison(config, worlds, models):
    runs, reports = Path("runs"), Path("reports")
    reference = extract(runs / "live-mvp-v2", config, worlds)
    new_runs = [row for model in models
                for row in extract(runs / f"live-compare-v2-{model}", config, worlds, model=model)]
    for row in new_runs:
        del row["trace"]
    write(reports / "model_comparison_runs.csv", new_runs)
    grouped = defaultdict(list)
    for row in reference + new_runs:
        grouped[row["model"], row["group"]].append(row)
    summary, learn = [], {}
    for (model, group), rows in grouped.items():
        structured = [row for row in rows if row["family"] != "null"]
        learn[model, group] = structured
        null = [row for row in rows if row["family"] == "null"]
        calls = sum(row["calls"] for row in rows)
        summary.append(dict(model=model, group=group, runs=len(rows),
                            units=len(values(structured, "auc")), auc=average(structured, "auc"),
                            auc_without_initial_optima=average(
                                [row for row in structured if not row["started_optimal"]], "auc"),
                            regret=average(structured, "regret"), null_best=average(null, "best"),
                            calls=calls, tokens_in=sum(row["tokens_in"] for row in rows),
                            tokens_out=sum(row["tokens_out"] for row in rows),
                            cost_cny=sum(row["cost"] for row in rows),
                            api_errors=sum(row["failures"] for row in rows),
                            fallbacks=sum(row["fallback"] for row in rows),
                            conflicts=sum(row["conflicts"] for row in rows),
                            format_errors=sum(row["format_errors"] for row in rows) if model in models else None,
                            output_limit_hits=sum(row["output_limit_hits"] for row in rows)
                            if model in models else None,
                            mean_call_seconds=sum(row["call_seconds"] for row in rows) / calls
                            if model in models else None))
    comparisons = {}
    for model in ("qwen-flash", *models):
        for group in AGENT_GROUPS:
            current = learn[model, group]
            for ref_model, ref_group in [("numeric", "G3"), ("qwen-flash", group),
                                         (model, "G4"), (model, "G5")]:
                if model == ref_model and group == ref_group:
                    continue
                label = f"{model} {group} − {ref_model} {ref_group}"
                comparisons[label] = paired_auc(current, learn[ref_model, ref_group])
    for left, right in combinations(models, 2):
        for group in AGENT_GROUPS:
            label = f"{left} {group} − {right} {group}"
            comparisons[label] = paired_auc(learn[left, group], learn[right, group])
    output = dict(groups=summary, comparisons=comparisons)
    (reports / "model_comparison.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(row["model"], row["group"], f"AUC {row['auc']:.4f}",
              f"regret {row['regret']:.4f}", f"cost {row['cost_cny']:.4f} CNY")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--compare", nargs="+", choices=sorted(MODEL_RATES.keys() - {"qwen-flash"}))
    args = cli.parse_args()
    config = json.loads(Path("configs/mvp.json").read_text())
    worlds = {w.name:w for w in generate(config)}
    if args.compare:
        report_model_comparison(config, worlds, dict.fromkeys(args.compare))
        return
    runs = Path("runs")
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    main_runs = extract(runs/"live-mvp-v2",config,worlds)
    diagnostics = extract(runs/"live-diagnostic-v2",config,worlds,diagnostic=True)
    mock_runs = extract(runs/"mock-mvp-v2",config,worlds,mock=True)
    ranked = extract(runs/"live-ranked-v2",config,worlds,ranked=True)
    numeric = {r["world"]+r["group"]+str(r["seed"]):r["trace"]
               for r in mock_runs if r["model"] == "numeric"}
    for r in main_runs:
        if r["model"] == "numeric":
            require(r["trace"] == numeric[r["world"]+r["group"]+str(r["seed"])],
                    "numeric baseline not reproducible")
    totals = []
    for key, group in [("main",main_runs), ("diagnostic",diagnostics), ("mock",mock_runs),
                       ("ranked",ranked)]:
        totals.append(dict(mode=key, runs=len(group), **{k:sum(r[k] for r in group)
                           for k in ["calls","tokens_in","tokens_out","cost","failures",
                                     "fallback","conflicts"]},
                           p95_cost=float(np.quantile([r["cost"] for r in group],0.95))))
    summary, auc = [], {}
    for i in range(1,7):
        g = f"G{i}"
        subset = [r for r in main_runs if r["group"] == g]
        learn = [r for r in subset if r["family"] != "null"]
        null = [r for r in subset if r["family"] == "null"]
        auc[g] = values(learn,"auc")
        summary.append(dict(group=g, units=len(auc[g]), auc=average(learn,"auc"),
                            exclude_initial=average([r for r in learn if not r["started_optimal"]],"auc"),
                            regret=average(learn,"regret"), null_best=average(null,"best"),
                            cost=sum(r["cost"] for r in subset),
                            fallback=sum(r["fallback"] for r in subset),
                            collisions=sum(r["conflicts"] for r in subset)))
    comparisons = {}
    for g in ["G3","G4","G5"]:
        diff = np.array([v-auc[g][k] for k,v in auc["G6"].items()])
        samples = np.random.default_rng(701).choice(diff, (10000,len(diff))).mean(axis=1)
        comparisons["G6-"+g] = dict(delta=float(diff.mean()),
                                    ci=np.quantile(samples,[.025,.975]).tolist(),
                                    wins=int(sum(diff>1e-10)),ties=int(sum(abs(diff)<=1e-10)),
                                    losses=int(sum(diff < -1e-10)))
    feedback = []
    for group in ("AL","G4"):
        for enabled in (True,False):
            part = [r for r in diagnostics if r["group"]==group and r["feedback"]==enabled]
            correct = defaultdict(list)
            for row in part:
                correct[row["unit"],row["seed"]].append(row["sign_correct"])
            feedback.append(dict(group=group,feedback=enabled,rmse=average(part,"rmse"),
                                 value=average(part,"gp_recommendation_value"),
                                 both_correct=sum(all(v) for v in correct.values()),
                                 pair_seeds=len(correct)))
    with closing(sqlite3.connect(runs/"cost.sqlite")) as db:
        ledger = db.execute("SELECT status,count(*),sum(input),sum(output),sum(cost)/1e6 "
                            "FROM calls GROUP BY status").fetchall()
    sensitivity = dict(auc=average([r for r in ranked if r["family"]!="null"],"auc"),
                       outside_ranked_list=sum(r["outside_ranked_list"] for r in ranked))
    summary_json = dict(groups=summary,comparisons=comparisons,diagnostic=feedback,
                        ranked=sensitivity,
                        totals=totals,ledger=ledger,null_check=null_check(),
                        started_optimal=sum(r["started_optimal"] for r in main_runs))
    print(json.dumps(summary_json,indent=2))
    (reports/"checks.json").write_text(json.dumps(summary_json,indent=2),encoding="utf-8")
    for r in main_runs + diagnostics + ranked:
        r.pop("trace")
    write(reports/"results.csv",main_runs+diagnostics+ranked)
    write(reports/"summary.csv",summary)
    for name in ["schema.csv","audit.json"]:
        shutil.copyfile(runs/"audit"/name,reports/name)


if __name__ == "__main__":
    main()
