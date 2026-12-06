# Validation methodology

How reference answers are established and checked independently of any model being evaluated.

## 1. Where answers come from
Each image starts as a symbolic scene (nodes, links, weights, capacities, directions, positions). The reference answer is computed from that scene by code (`tasks/programs.py`, NetworkX). No model creates or grades an answer. Grading is exact match after normalisation (`evaluate/grader.py`).

## 2. Gates every item must pass (`validate/pipeline.py`)
| Gate | Checks | Model needed? |
|---|---|---|
| construction | well-formed item; params/evidence/answer refer to real nodes; question names every node asked about; canonical answer format | no |
| redundant_solver | independent second implementation (no NetworkX: BFS, Dijkstra, union-find, brute-force bridges, Edmonds-Karp, segment intersection) must agree | no |
| evidence_ablation (structural) | evidence boxes exist, are in bounds, sit on drawn content; masking them changes the image | no |
| render_consistency, legibility | owned by the renderer (M2); plug in via `extra_gates` | no |
| blind_baseline | text-only model must not beat majority-class baseline (exact binomial test); non-yes/no items it gets right are dropped | yes (text only) |
| balance (dataset) | yes share per task in [0.40, 0.60]; no single answer above 45% | no |

A rejected item takes its twin partner with it. Every rejection is logged with gate and reason (`rejections.jsonl`); pass rates go to `results/validation_report.md`.

## 3. Twins
A twin differs by one edit with node positions unchanged. Its answer is recomputed by the answer engine and only twins whose answer changes are kept.

## 4. Limits of the guarantees
- Two implementations agreeing rules out a bug in one alone, not a shared misreading of a question's meaning. Humans check wording in the audit sample.
- Structural ablation shows evidence boxes point at drawn content; `analyze_masked_results` tests answer recoverability with a model.
- The blind baseline is evidence, not proof, of no textual shortcut.
- Scenes are synthetic; results describe these diagrams only.

## 5. Generator defects the gates found (regression-tested)
- Ambiguous crossing wording ("SUB-5-SUB-1 and GEN-3-GEN-2"): template rewritten.
- Per-task answer skew hidden by global yes/no balance: generator now balances per task and caps any answer at 40%.
- Twin edits leaving an empty node set as answer: such twins are no longer produced.
