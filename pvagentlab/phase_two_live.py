"""Metered WP5 model runs with per-decision journals and offline replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import subprocess

from .broker import Broker
from .isolation import Worker, verify
from .phase_two import (build_jobs, execute, normalized_trace, save_task, summarize,
                        write_json)
from .policy import ask
from .runner import decide
from .science import generate_science


class DecisionJournal:
    def __init__(self, path, run, seed, broker):
        self.path = path
        self.run = run
        self.seed = seed
        self.broker = broker
        self.entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        self.random = random.Random(seed)
        if broker:
            with sqlite3.connect(broker.path) as db:
                recorded = {row[0] for row in db.execute("SELECT rowid FROM calls WHERE run=?", (run,))}
            journaled = {call["call_id"] for entry in self.entries for call in entry["calls"]}
            if recorded != journaled:
                raise RuntimeError(f"Unjournaled paid calls for {run}; inspect ledger before resuming")

    def __call__(self, answer, turn):
        digest = hashlib.sha256(answer["prompt"].encode()).hexdigest()
        if turn < len(self.entries):
            entry = self.entries[turn]
            if entry["prompt_hash"] != digest or entry["proposal"] not in answer["rank"]:
                raise ValueError(f"Journal diverged at {self.run} turn {turn + 1}")
            # Reproduce the random generator state when the original parser fell back.
            if entry["fallback"]:
                self.random.choice(answer["rank"])
            return entry
        if turn != len(self.entries) or self.broker is None:
            raise ValueError(f"Journal incomplete at {self.run} turn {turn + 1}")
        proposal, calls, card, fallback = decide(answer, self.broker, self.run,
                                                 self.seed + 3 * turn, self.random)
        entry = dict(proposal=proposal, calls=calls, card=card, fallback=fallback, prompt_hash=digest)
        self.entries.append(entry)
        write_json(self.path, self.entries)
        return entry


def jobs_for(kind, tasks, seeds):
    if kind == "pilot":
        subset = [task for task in tasks if task.unit in ("s1-00", "s2-00", "null-00-0")]
        return [(task, group, seeds[0], "F1")
                for task in subset for group in ("G4", "G5", "G6")]
    if kind == "main":
        return [job for job in build_jobs("main", tasks, [], seeds) if job[1] in ("G4", "G5", "G6")]
    if kind == "feedback":
        return [job for job in build_jobs("feedback", tasks, [], seeds) if job[1] == "G4"]
    if kind == "collaboration":
        return build_jobs("collaboration", tasks, [], seeds)
    if kind == "pv":
        systems = ("meso-nip", "planar-nip", "planar-pin")
        subset = [next(task for task in sorted(tasks, key=lambda item: item.name)
                       if task.name.startswith(f"p2-{system}-") and len(task.x) == 128)
                  for system in systems]
        return [(task, group, seed, "F1") for task in subset
                for group in ("G4", "G5", "G6") for seed in seeds]
    raise ValueError(kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, choices=["pilot", "main", "feedback", "collaboration", "pv"])
    parser.add_argument("--model", default="deepseek-v4.1-flash-1214",
                        choices=["deepseek-v4.1-flash-1214", "qwen-flash"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--csv", type=Path, default=Path("data/raw/Perovskite_database_content_all_data.csv"))
    args = parser.parse_args()
    config_path = Path("configs/phase_two.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    tasks = list(generate_science(config))
    if args.batch == "pv":
        from .pv_replay import build_pv
        tasks = build_pv(args.csv, Path("runs/phase2-pv-v2"), config["root_seed"], export=False)
    jobs = jobs_for(args.batch, tasks, config["strategy_seeds"])
    folder = Path("runs", f"phase2-live-{args.batch}-{args.model}-v2")
    for subdir in ("public", "private", "traces", "decisions"):
        (folder / subdir).mkdir(parents=True, exist_ok=True)

    fingerprint = hashlib.sha256(config_path.read_bytes())
    for module in sorted(Path("pvagentlab").glob("*.py")):
        fingerprint.update(module.read_bytes())
    stamp = folder / "fingerprint"
    if not args.replay and stamp.exists() and stamp.read_text() != fingerprint.hexdigest():
        raise ValueError(f"Code/config changed for {folder}; start a new batch")
    if not args.replay:
        stamp.write_text(fingerprint.hexdigest())
        write_json(folder / "isolation.json", verify(args.csv))
        used = {task.name: task for task, *_ in jobs}
        write_json(folder / "manifest.json", [task.manifest() for task in used.values()])
        for task in used.values():
            save_task(folder, task)

    broker_config = dict(model=args.model, max_output=96, cost_limit_cny=99, token_limit=120000)
    broker = None if args.replay else Broker(broker_config, "runs/cost.sqlite")

    def run(job):
        task, group, seed, condition = job
        name = f"{task.name}-{group}-{seed}-{condition}"
        run_id = f"{folder.name}/{name}"
        trace_path = folder / "traces" / (name + ".json")
        journal_path = folder / "decisions" / (name + ".json")
        if not trace_path.exists():
            if args.replay:
                raise FileNotFoundError(trace_path)
            journal = DecisionJournal(journal_path, run_id, seed, broker)
            with Worker() as worker:
                trace = execute(task, group, seed, condition, config, worker.call, journal)
            trace["model"] = args.model
            write_json(trace_path, trace)
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        journal = DecisionJournal(journal_path, run_id, seed, None)
        expected = execute(task, group, seed, condition, config, ask, journal)
        expected["model"] = args.model
        if json.loads(json.dumps(normalized_trace(expected))) != normalized_trace(trace):
            raise ValueError(f"Replay mismatch: {run_id}")
        return trace

    traces = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            traces.append(future.result())
            if done % 10 == 0 or done == len(jobs):
                print(f"{folder} {done}/{len(jobs)} verified", flush=True)
    summary = summarize(traces)
    summary["model"] = args.model
    summary["usage"] = {key: sum(row["usage"][key] for row in traces)
                        for key in ("calls", "tokens", "estimated_cny", "failures", "truncations", "fallbacks")}
    summary["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write_json(folder / "summary.json", summary)


if __name__ == "__main__":
    main()
