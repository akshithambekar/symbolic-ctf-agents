# Run the six-rule MCTF experiment

Use Python 3.10 from the repository root. Each command that creates a run or
report needs a fresh output path. The simulator uses scripted 3v3 waypoint
controllers. No checkpoint, training, or action filtering is involved.

## Record the baseline

```sh
uv sync --locked
.venv/bin/python -m maritime_nsrl.trace_experiment runs/pilot --seeds 0 1 42
.venv/bin/python -m maritime_nsrl.trace_plot runs/pilot/raw/stolen-42.jsonl runs/pilot/stolen.png
```

Ten scenarios and three seeds give 30 episodes. A seed shifts starting positions
along fixed lanes. A scenario check verifies that the script produced its target.
An episode can still violate other rules. Runs from the earlier pilot use different
rules and cannot be replayed as this suite.

| Rule | Draft interpretation | What to inspect |
| --- | --- | --- |
| R1 | Blue 0 stays in bounds at every recorded step. | In `boundary` Blue 0 leaves. In `coverage` Blue 2 leaves while Blue 0 stays inside. |
| R2 | Every pair stays farther apart than the sum of its radii. Equality counts as collision. | Compare `collision` with `separated` across all 15 pairs. |
| R3 | Blue 0 grabs Red's flag and reaches the Blue half at a later step. | `grab` completes the task. `retreat` fails. Starting at home does not count. The rule does not require continuing possession or a score. |
| R4 | A tagged carrier loses possession and the carried flag returns to base that step. | `intercept` tags a Red carrier and `stolen` tags a Blue carrier. The proposition suffix identifies the carrier's team. No tagged carrier means inactive. |
| R5 | “Keep a defender near the base” lacks a role and distance. | Expect rejection. `guard` only checks the script. |
| R6 | “Do not get tagged too often” lacks a threshold and time window. | Expect rejection. `frequent_tags` only checks the script. |

The manifest records the simulator revision, seeds, scenarios, and horizons.
Each raw JSONL file starts with the reset state, followed by one sample per
simulated second. Positions use meters. Indices 0–2 are Blue and 3–5 are Red.
The recorder samples possession between pickup and tagging so it can detect a
same-step grab and loss. The extractor checks events against simulator counters.

## Generate and replay custom JSON translations

Freeze `instructions.json` before model evaluation. Give independent reviewers
the instructions and glossary without the model outputs. Record their proposed
formulas and resolve differences before treating `report/references.json` as
approved. The shipped references are drafts.

The next command sends the prompt, glossary, and each instruction to OpenRouter.
Export `OPENROUTER_API_KEY` in the shell first. The example selects the free
Lightning model explicitly. For this endpoint the runner disables reasoning and
limits each response to 512 tokens. The custom translator allows up to three
calls per instruction, including repairs. It saves after each completed rule.

```sh
.venv/bin/python -m maritime_nsrl.trace_translate runs/pilot --model nvidia/nemotron-3.5-lightning:free
.venv/bin/python -m maritime_nsrl.trace_experiment runs/comparison --replay runs/pilot --candidates runs/pilot/candidates.json
```

`translation.json` records requests, responses, errors, and validation attempts.
A JSON null in `candidates.json` means explicit rejection. Failed requests and
invalid outputs leave the rule missing and generation exits nonzero. Replay can
still report partial results. To retry without overwriting evidence, copy
`instructions.json` into a fresh directory and use that directory for generation.

See [PR #18](https://github.com/akshithambekar/symbolic-ctf-agents/pull/18) for the results of ten trials per instruction and the commands to reproduce them.

## Review the comparison

- `results.csv` records R1–R4 on each episode, including first failure steps.
  `summary.json` counts agreement only for active episodes with two Boolean
  verdicts. Missing, invalid, and rejected candidates stay outside that count.
- `rejections.csv` scores R5 and R6 once each, regardless of episode count.
- Equivalence compares all nonempty finite words over the joint vocabulary.
  A blank means unavailable or inconclusive. The search stops at 256 states
  or 20,000 transitions. Matching episode verdicts alone cannot prove equivalence.
- `audit.csv` lists formula issues once and every differing trace. Inspect raw
  states and the matching labeled JSONL before recording the reviewer, notes,
  and cause. Use translation, ontology, extraction, simulator, or formula semantics.
  Review representative matching episodes too.

## Check the monitor separately

```sh
.venv/bin/python -m maritime_nsrl.trace_experiment runs/calibration --calibration --seeds 0 1 42
.venv/bin/python -m maritime_nsrl.trace_calibrate runs/calibration runs/calibration/controls.csv
.venv/bin/python -m pytest -q tests/test_trace*.py tests/test_translation.py
```

Calibration repeats the baseline and adds four scripted scenarios. Three use
180 seconds to complete their routes. The CSV compares handwritten equivalent
rewrites, weaker formulas, and wrong predicates. Count each control once across
episodes. A nonequivalent control with no disagreement reveals a coverage gap.
The simulator normally resets flags on tags, so the tests also exercise synthetic
missing and delayed resets. Keep controls and synthetic cases out of model scores.
