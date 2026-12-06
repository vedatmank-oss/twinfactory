# Analysis guide (M4)

```
python scripts/run_evaluation.py --data data/final --variants direct,enumerate,blind --out results/run.jsonl
python scripts/run_analysis.py   --data data/final --results results/run.jsonl --out results
```
Outputs: `results/analysis_report.md`, `results/figures/*.png`, `results/frame.csv` (one row per item x model x variant).

| Section | Question it answers | Source |
|---|---|---|
| Leaderboard | Which model is best, and is the gap real? | Wilson CI, scene-cluster bootstrap, exact McNemar |
| Strengths/weaknesses | Which task types and capabilities fail? | accuracy by task_type/capability |
| Difficulty scaling | Does accuracy fall as graphs grow? | accuracy by node count |
| Twin test | Does the model look at the picture? | pair_acc vs flip_fail |
| Image worth | Can it be solved without the picture? | `blind` variant vs `direct` |
| Perception vs reasoning | Misread the graph, or reasoned badly? | `enumerate` variant, links_f1 |
| Calibration | Does stated confidence track accuracy? | ECE, reliability diagram |
| Failure taxonomy | How do answers go wrong? | api_error, truncated, no_json, bad_format, off_by_one, wrong |
| Hardest items | What to hand-audit first | items most models miss |

Run `direct` plus `enumerate` and `blind` to fill every section. Writing the findings: quote numbers from
the report only, state the sample size, and do not rank models whose confidence intervals overlap.
