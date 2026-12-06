# TwinFactory

An automated factory for visual reasoning tasks over **network diagrams**, with reference answers
that are verified without ever asking the model under test.

Built for Track 2, "Visual Task Factory".

---

## The idea in one paragraph

Most synthetic-VQA pipelines draw a picture and then ask a model what is in it. That makes the
label only as trustworthy as the labeller. TwinFactory runs the other way round: it **starts from a
symbolic graph**, computes the answer from that graph **in code**, and only then draws the picture.
The answer is therefore true by construction. Everything after that exists to attack the claim that
an item is actually answerable *from the image* - a second independent solver, a text-only baseline,
evidence ablation, and **twins**: minimal pairs of near-identical images where one edited link flips
the answer. A model that is pattern-matching on the question text instead of reading the diagram
scores near chance on twins no matter how good its overall accuracy looks.

```
scene (graph)  ─▶ answer computed in code ─▶ question ─▶ picture ─▶ gates ─▶ evaluation ─▶ analysis
                        (never a model)                            │
                                                     twin: one link changed, answer flips
```

## Quick start

```bash
pip install -e ".[dev]"

# 1. build a validated dataset (scenes -> layout -> images -> questions -> gates)
python scripts/build_dataset.py --difficulty medium --scenes 60 --out data/final

# 2. evaluate (needs API keys in the environment; see below)
export ANTHROPIC_API_KEY=...
python scripts/run_evaluation.py --data data/final --images data/final/images \
       --variants direct,enumerate,blind --out results/run.jsonl

# 3. analyse
python scripts/run_analysis.py --data data/final --results results/run.jsonl --out results
```

Before spending anything: `python scripts/run_evaluation.py --data data/final --dry-run` prints an
estimated cost per model. Start with `--limit 10`.

## What makes an item trustworthy

| Gate | Catches | Uses a model? |
|---|---|---|
| construction | malformed items, slots left unfilled, answers in the wrong format | no |
| **redundant_solver** | a bug in the answer engine - a second implementation sharing no code (BFS, Dijkstra, union-find, brute-force bridges, Edmonds-Karp, segment intersection) must agree | no |
| **render_consistency** | a link in the data that never made it into the PNG | no |
| **legibility** | a link drawn through a node it does not touch, overlapping nodes, a number label that could belong to either of two links | no |
| evidence_ablation | evidence boxes that miss the thing they point at; answers still recoverable once the evidence is painted out | structural: no |
| blind_baseline | questions answerable from the text alone | yes (text only) |
| balance | an answer prior a model could exploit (per task type, not just overall) | no |

A rejected item takes its twin partner with it, and every rejection is logged with its gate and
reason. See `docs/validation_methodology.md`, including what these gates do **not** prove.

## What the evaluation measures

Beyond accuracy, the harness is built to tell *why* a model failed:

- **twin consistency** - got both halves of a minimal pair right, versus gave the same answer to
  both (the signature of ignoring the image)
- **perception vs reasoning** - the `enumerate` prompt makes the model list every link it sees
  first; that list is scored against the true edge list, which separates "misread the diagram"
  from "read it correctly and reasoned badly"
- **image worth** - accuracy with the picture minus accuracy from the question text alone
- **calibration, failure taxonomy, cost, scaling with graph size**

Grading is exact match against the code-computed answer. No model grades another model.
See `docs/analysis_guide.md`.

## Layout

```
src/twinfactory/
  scene/      sample a random graph (+ mutations that make twins)
  tasks/      question programs, templates, answer computation, twin construction, balancing
  render/     layout search, drawing, evidence boxes, render-side gates
  validate/   the gates above and the pipeline that applies them
  evaluate/   provider adapters, async runner with cache + resume, parser, grader, cost
  analysis/   metrics, statistics, figures, auto-written report
scripts/      build_dataset · run_validation · run_evaluation · run_analysis
configs/      difficulty knobs, task mix, models
docs/         validation methodology, analysis guide
tests/        160 tests
```

## Difficulty knobs

Graph size and density, weighted / capacitated / directed, connected or not, visual skin
(plain, power grid, IT topology, supply chain), layout family, and task level 1-5 from reading a
label to adversarial crossing questions. Skins change only appearance, so the same graph has the
same answer under every skin - which is what makes appearance a clean knob.

## API keys

Keys are read from environment variables named in `configs/models.yaml` (`ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, `GEMINI_API_KEY`). Never put a key in the file or in git. The loader refuses to
start if a model's key is missing or its `model_id` is still a placeholder.

Responses are cached in SQLite and results are append-only JSONL, so an interrupted run resumes
with `--out` pointing at the same file and costs nothing for work already done.

## Tests

```bash
python -m pytest tests -q
```

Covers the answer engine against the independent solver on thousands of generated items, the
adapters against mocked HTTP and a real local server, every gate against deliberately corrupted
data, and the renderer against the geometry the questions assume.
