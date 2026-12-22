"""Paired development runs. API access requires an explicit --live switch."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np

from .broker import Broker, Limit, MODEL_RATES
from .isolation import Worker, verify
from .oracle import Oracle
from .policy import posterior
from .worlds import generate, null_check


def score(y, chosen, m, budget, recommendation):
    best = np.maximum.accumulate(y[list(chosen)])
    optimum = float(max(y))
    start = float(best[m - 1])
    curve = np.pad(best[m:], (0, budget - len(best) + m), constant_values=best[-1])
    gain = (curve - start) / (optimum - start) if optimum > start else np.ones(budget)
    return dict(auc=float(np.mean(gain)), regret=float(optimum - best[-1]),
                rec_regret=float(optimum - y[recommendation]), initial_best=start,
                started_optimal=start == optimum, best=float(best[-1]))


def schedule(group, turn, rewards, counts):
    if group not in ("G5", "G6"):
        return 0
    if group == "G5" or turn < 4 or turn % 5 == 4 or max(rewards) == 0:
        return turn % 4
    return max(range(4), key=lambda i: rewards[i] / counts[i]
               + math.sqrt(2 * math.log(turn) / counts[i]))


def visible(group, initial, records, role):
    records = [r for r in records if group != "G5" or r["agent"] == role]
    history = initial + [(r["id"], r["value"]) for r in records]
    cards = [r["card"] for r in records if r["card"]][-4:]
    return history, cards


def decide(answer, broker, run, seed, rng, ranked=False):
    if "prompt" not in answer:
        return answer["rank"][0], [], None, False
    if broker is None:
        return answer["default"], [], {"hypothesis": "mock tool", "direction": "unknown"}, False
    calls = []
    for attempt in range(3):
        reply, info = broker.call(run, answer["prompt"], seed + attempt)
        calls.append(info)
        if info["status"] != "ok":
            if info["status"] in ("http_400", "http_401", "http_403", "http_404"):
                raise RuntimeError(info["status"])
            time.sleep(2**attempt)
            continue
        try:
            card = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
            choice = card["choice"].strip().upper()
            if ranked:
                if sorted(choice) != sorted(answer["mapping"]):
                    raise ValueError("expected permutation")
                answer["reserves"] = [answer["mapping"][letter] for letter in choice]
                choice = choice[0]
            candidate = answer["mapping"][choice]
            if candidate in answer["rank"]:
                return candidate, calls, {"hypothesis": str(card.get("hypothesis", ""))[:100],
                                          "direction": str(card.get("direction", ""))[:12]}, False
        except (TypeError, KeyError, ValueError, AttributeError):
            pass
        info["format_error"] = True
    return rng.choice(answer["rank"]), calls, None, True


def run_one(world, group, seed, config, broker, target, commit, feedback=True, ranked=False):
    run = f"{target.parent.name}/{target.stem}"
    budget, m = config["additional"], config["initial"]
    oracle = Oracle(world.x, world.y, world.initial, budget, feedback)
    initial = oracle.initialize(world.initial)
    public = oracle.describe()
    records = []
    available = set(range(len(world.x))) - set(world.initial)
    rng = random.Random(seed)
    counts, rewards = [0] * 4, [0.0] * 4
    start = time.monotonic()
    best_id, best = max(initial, key=lambda p: p[1])
    stopped = None
    with Worker() as worker:
        for turn in range(budget):
            role = schedule(group, turn, rewards, counts)
            history, cards = visible(group, initial, records, role)
            request = dict(x=public["x"], group=group, role=role, history=history,
                           cards=cards, left=budget-turn, seed=seed)
            answer = worker.call(request)
            if ranked:
                answer["prompt"] = answer["prompt"].replace(
                    "Choose one NEW letter A through J.",
                    "Rank all ten options, best first. choice must be a permutation of "
                    "ABCDEFGHIJ, exactly ten letters, no spaces. Hypothesis refers to first."
                ).replace('"choice":"A"', '"choice":"ABCDEFGHIJ"')
            try:
                proposal, calls, card, fallback = decide(answer, broker, run, seed + 3*turn, rng, ranked)
            except Limit as limit:
                stopped = str(limit)
                break
            candidate = proposal
            if candidate not in available:
                if group != "G5":
                    raise RuntimeError("unexpected duplicate")
                reserves = answer.get("reserves", []) + answer["rank"]
                candidate = next(i for i in reserves if i in available)
                card = None
            available.remove(candidate)
            _, value = oracle.query([candidate])[0]
            if card:
                card.update(evidence=[i for i, v in history if v is not None],
                            hypothesis_id=turn, agent=role, proposed=candidate)
            counts[role] += 1
            if value is not None and value > best:
                rewards[role] += 1
                best_id, best = candidate, value
            records.append(dict(turn=turn+1, agent=role, proposed=proposal, id=candidate,
                                value=value, left=budget-turn-1, visible=[i for i, _ in history],
                                card=card, calls=calls, fallback=fallback, reserves=answer.get("reserves"),
                                timestamp=datetime.now(timezone.utc).isoformat()))
    seen = oracle.status()["seen"]
    known = [i for i, v in seen.items() if v is not None]
    y = np.array([seen[i] for i in known])
    if not feedback:
        mu, _ = posterior(world.x[known], y, world.x)
        best_id = int(mu.argmax())
    chosen = oracle.submit(best_id)
    metrics = score(world.y, chosen, m, budget, best_id)
    mu, sd = posterior(world.x[known], y, world.hold_x)
    error = mu - world.hold_y
    metrics.update(rmse=float(np.sqrt(np.mean(error**2))),
                   coverage90=float(np.mean(abs(error) <= 1.644854 * sd)),
                   recommended=float(world.y[best_id]))
    if world.pair:
        intervention = world.hold_x.copy()
        intervention[:, -1] = 0
        base, _ = posterior(world.x[known], y, intervention)
        metrics["sign_correct"] = bool((mu.mean() > base.mean()) == world.name.endswith("-1"))
    result = dict(run=run, commit=commit, world=world.name, family=world.family,
                  pair=world.pair, seed=seed, group=group, initial=initial, feedback=feedback,
                  model=broker.model if broker and group in ("G4","G5","G6") else
                        ("mock" if group in ("G4","G5","G6") else "numeric"),
                  records=records, recommendation=best_id, stopped=stopped,
                  seconds=time.monotonic()-start, metrics=metrics)
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    temp.replace(target)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--csv", default="data/raw/Perovskite_database_content_all_data.csv")
    cli.add_argument("--mode", choices=["smoke", "pilot", "mvp", "diagnostic", "ranked", "compare"],
                     default="smoke")
    cli.add_argument("--model", choices=sorted(MODEL_RATES))
    args = cli.parse_args()
    config = json.loads(Path("configs/mvp.json").read_text())
    if args.model:
        config["model"] = args.model
    if args.mode == "compare" and not args.live:
        cli.error("compare requires --live")
    if args.model and (not args.live or args.mode not in ("pilot", "compare")):
        cli.error("--model requires --live and --mode pilot or compare")
    worlds = list(generate(config))
    groups = ["G1","G2","G3","G4","G5","G6"]
    seeds = config["strategy_seeds"]
    conditions = [True]
    if args.mode == "smoke":
        worlds = [w for w in worlds if w.family in ("quadratic", "null")][:8]
        seeds = seeds[:1]
    if args.mode == "pilot":
        worlds, seeds = worlds[:1], seeds[:1]
    if args.mode == "compare" or (args.mode == "pilot" and args.model):
        groups = ["G4", "G5", "G6"]
    if args.mode == "diagnostic":
        worlds, groups, conditions = [w for w in worlds if w.pair], ["AL", "G4"], [True, False]
    if args.mode == "ranked":
        if not args.live:
            cli.error("ranked G5 sensitivity requires --live")
        groups = ["G5"]
    folder = Path("runs", ("live-" if args.live else "mock-") + args.mode + "-v2")
    if args.model or args.mode == "compare":
        folder = folder.with_name(f"{folder.name}-{config['model']}")
    folder.mkdir(parents=True, exist_ok=True)
    check = dict(isolation=verify(args.csv), null=null_check())
    if not check["null"]["passed"]:
        raise RuntimeError(check)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print(check, flush=True)
    broker = Broker(config, "runs/cost.sqlite") if args.live else None
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for file in sorted(Path("pvagentlab").glob("*.py")):
        if file.stem in {"audit", "reporting"}:
            continue
        fingerprint.update(file.read_bytes())
    stamp = folder / "fingerprint"
    expected = {f"{args.mode}-{w.name}-{g}-{s}-{int(f)}.json"
                for w in worlds for g in groups for s in seeds for f in conditions}
    if stamp.exists() and expected == {p.name for p in folder.glob("*.json")}:
        print("Complete existing batch; use reporting to validate recorded traces.")
        return
    if stamp.exists() and stamp.read_text() != fingerprint.hexdigest():
        raise RuntimeError("Code/config changed: use a fresh run directory")
    stamp.write_text(fingerprint.hexdigest())
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = []
        for seed in seeds:
            for world in worlds:
                for group in groups:
                    for feedback in conditions:
                        key = f"{args.mode}-{world.name}-{group}-{seed}-{int(feedback)}"
                        target = folder / (key + ".json")
                        if not target.exists():
                            jobs.append(pool.submit(run_one, world, group, seed, config,
                                                    broker, target, commit, feedback, args.mode == "ranked"))
        for done, f in enumerate(as_completed(jobs), 1):
            try:
                f.result()
            except Exception:
                for job in jobs:
                    job.cancel()
                raise
            if done % 10 == 0 or done == len(jobs):
                print(folder, done, "/", len(jobs), flush=True)


if __name__ == "__main__":
    main()
