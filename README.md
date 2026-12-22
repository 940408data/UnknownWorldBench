# UnknownWorldBench

UnknownWorldBench is a development benchmark for budgeted search, feedback adaptation,
mechanism-oriented prediction, and the PV-AgentLab application replay.

## 研究接续

[第一阶段交接摘要](reports/phase_one_handoff.md) · [第二阶段规划与任务书](reports/phase_two_plan.md)

## Phase one

[第一阶段实跑报告](reports/phase_one.md) · [光伏数据审计](reports/audit_report.md) · [逐次结果](reports/results.csv)

The first phase implements seeded finite-pool worlds, a trusted budgeted oracle, six
comparison groups, a network-disabled policy worker, a metered Qwen gateway, and a
read-only audit of the pinned Perovskite Database v1.0.1.

## Phase two

[开发报告](reports/phase_two.md) · [科学模型卡](reports/phase_two_model_cards.md) ·
[光伏来源审查](reports/phase_two_pv_sources.md) · [汇总数据](reports/phase_two_results.json)

The WP5 batches contain independent scientific development worlds, fixed-feedback
controls, collaboration ablations, and source-traceable PV retrieval pools.
Results are development evidence. Private task values, source-row mappings, model
decision journals, and individual trajectories are retained in the ignored `runs/`
directory.

Given the archived runs, validate their accounting, feedback, visibility, PCE
provenance and scores with `python tests/verify_phase_two.py`. Rebuild the public
summary with `python tests/summarize_phase_two.py`. Replay an existing live batch
without making API calls using, for example,
`python -m pvagentlab.phase_two_live --batch main --replay`.
Starting a live batch without `--replay` incurs API charges and requires
`DASHSCOPE_API_KEY`; the metering ledger is shared with phase one.

The public reports are in `reports/`. Private labels, private provenance records,
trajectory JSON, and the cost ledger stay outside Git. The pinned raw CSV is tracked
at `data/raw/Perovskite_database_content_all_data.csv`; it is the Zenodo archive with
SHA-256 `e722ded60e6162a47b00746c6215498dcf0ce9dd004703fd01ab560dfc213ba2`.

## Reproduce

1. Create a Python 3.12 virtual environment and install `numpy==2.3.5`. The pinned
   raw CSV ([Zenodo archive](https://doi.org/10.5281/zenodo.5837035)) is tracked at
   `data/raw/Perovskite_database_content_all_data.csv`; pass a different path via
   `--csv` for the host-file isolation check and `--input` for the audit.
2. Build the policy image with `docker build -t uwb-policy:1 .`.
3. Run `python -m unittest discover -s tests -v`.
4. Run `python -m pvagentlab.runner --mode smoke`.

For the complete development runs, execute these commands from a fresh checkout.
The last three runner commands incur API charges. Each completed batch persists in
its own directory. Reruns resume missing trajectories, subject to the original
code and configuration fingerprint. Use a fresh directory for a new experiment.

~~~sh
python -m pvagentlab.audit
python -m pvagentlab.runner --mode mvp
python -m pvagentlab.runner --mode mvp --live
python -m pvagentlab.runner --mode diagnostic --live
python -m pvagentlab.runner --mode ranked --live
python -m pvagentlab.reporting
~~~

The evaluator reads all four local batches to reproduce the public CSV summaries.
The usage ledger also includes pilot calls when available. The cloud model alias
and nonzero temperature allow variability across runs. Exact archived run commits
are recorded in the results table. Only synthetic public observations go to Qwen.

To compare Qwen4-Max and DeepSeek with the archived phase-one experiment, run the
commands below from the same checkout used for the completed phase-one MVP.
This reuses its numeric baselines and qwen-flash trajectories.

~~~sh
python -m pvagentlab.runner --mode compare --live --model qwen4-max
python -m pvagentlab.runner --mode compare --live --model deepseek-v4.1-flash-1214
python -m pvagentlab.reporting --compare qwen4-max deepseek-v4.1-flash-1214
~~~

The follow-up uses the same worlds, strategy seeds, turn budget, prompt rendering,
temperature, and output limit. Both models share the same metering database.
DeepSeek estimates use the Beijing peak price throughout.

The live Qwen gateway requires `DASHSCOPE_API_KEY` and the `--live` switch. It uses a
persistent SQLite budget ledger and a maximum of 99 CNY for the development project.
The current reports are development evidence, not a preregistered confirmation result.

## Layout

`pvagentlab/worlds.py` contains development generators. `oracle.py` enforces query
budgets. `policy.py` is executed in the isolated container. `runner.py` creates
paired trajectories. `audit.py` screens the local PV archive. `reporting.py` replays
trajectories before producing summaries.
