"""Reproduce the WP5 public summaries from archived, verified trajectory files."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvagentlab.phase_two import summarize


def traces(folder, groups=None):
    rows = []
    for path in sorted((Path("runs") / folder / "traces").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if groups is None or row["group"] in groups:
            rows.append(row)
    if not rows:
        raise ValueError(f"No trajectories in {folder}")
    return rows


def summary_file(folder):
    return json.loads((Path("runs") / folder / "summary.json").read_text(encoding="utf-8"))


def main():
    prefix = "phase2-live-"
    deepseek = "deepseek-v4.1-flash-1214-v2"
    batches = {
        "deepseek_pilot": prefix + "pilot-" + deepseek,
        "qwen_pilot": prefix + "pilot-qwen-flash-v2",
        "deepseek_main": prefix + "main-" + deepseek,
        "deepseek_feedback": prefix + "feedback-" + deepseek,
        "deepseek_collaboration": prefix + "collaboration-" + deepseek,
        "deepseek_pv": prefix + "pv-" + deepseek,
    }
    main_rows = traces("phase2-main-v1", {"G1", "G2", "G3", "MF"})
    main_rows += traces(batches["deepseek_main"])
    pv_model = traces(batches["deepseek_pv"])
    pv_tasks = {row["task_id"] for row in pv_model}
    pv_rows = [row for row in traces("phase2-pv-v2") if row["task_id"] in pv_tasks]
    pv_rows += pv_model
    result = {
        "description": "WP5 development runs; effects aggregate independent instances or counterfactual pairs.",
        "combined_main": summarize(main_rows),
        "combined_pv_development": summarize(pv_rows),
        "model_runs": {key: summary_file(folder) for key, folder in batches.items()},
        "pv_numeric": summary_file("phase2-pv-v2"),
    }
    path = Path("reports/phase_two_results.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
