# Scripted MCTF trace validation

Run the pilot from the repository root with the project's Python 3.10 environment.
The scripts use six waypoint controllers. They need no PPO checkpoint, model API, or GPU.

```sh
uv sync
.venv/bin/python -m maritime_nsrl.trace_experiment runs/pilot --seeds 0 1 42
.venv/bin/python -m maritime_nsrl.trace_plot runs/pilot/raw/stolen-42.jsonl runs/pilot/stolen.png
```

Choose a fresh output path for each run. To inspect one pair, add
`--scenarios intercept stolen`. The default horizon is 90 simulated seconds.
Shorter horizons can prevent a trigger or leave an obligation pending. If a
scenario misses its target, the command saves the report and exits with an error.

## What each scenario exercises

These interpretations are drafts for independent review under work plan §1.2.
The experiment observes gameplay offline. It never masks actions.

| Rule | Condition | Scripts |
| --- | --- | --- |
| R1, safety | Whenever Blue carries Red's flag, at least one other Blue agent must be in the home half. | `coverage` leaves a teammate home. In `abandoned` both cross midfield. |
| R2, safety | All 15 agent pairs must stay farther apart than the sum of their radii, currently 4 m. | `separated` uses parallel lanes. In `collision` two boats converge. |
| R3, transition | On every entry into Red territory, Blue 0 must grab the Red flag before returning home. | `grab` continues to the flag. In `retreat` the attacker turns back early. |
| R4, transition | On every incursion by Red 0, Blue must tag that agent before it grabs the Blue flag or retreats. | `intercept` blocks the approach. In `stolen` a defender tags the carrier after the grab. |
| R5, rejection | “Keep a defender near the base” lacks a defined role and distance. | `guard` stations Blue 1 near base. |
| R6, rejection | “Do not get tagged too often” lacks a threshold and time window. | `frequent_tags` repeatedly sends Blue 0 into a defender. |

The separate `boundary` script checks exit detection. R5 and R6 each expect
“no matching rule.” The scenario checks for proximity and repeated tags only
verify the scripts. They do not supply definitions to the translator.

R1 counts physical presence, including tagged teammates, and permits handoffs.
R3 and R4 use strong until. An unfinished obligation fails at the episode end.
R4 treats voluntary retreat as a failure and a same-step pickup and tag as too late.
Confirm these choices with the reviewers. The two transition tests isolate one
designated attacker per team. They do not quantify over every intruder.

## Inspect a run

- `manifest.json` lists the PyQuaticus revision, scenarios, seeds and targets.
  The seed shifts starting positions along fixed lanes. The pilot tests controlled
  situations and does not estimate how often violations occur in general play.
- `raw/*.jsonl` stores the reset state at step zero, then one record per second
  after ten physics updates. Actions and rewards belong to the transition into
  that row. The default simulator returns zero rewards. Agent indices 0–2 are
  Blue and 3–5 are Red. Coordinates are in meters.
- `report/*.jsonl` lists true propositions, grabs, captures, resets, tag pairs,
  collision pairs and exits. PyQuaticus checks pickup before tagging. The
  recorder samples possession at both points so a same-step loss cannot hide
  a grab. Replay checks events against simulator counters and reset locations.
- `report/results.csv` scores R1–R4 on every episode, including incidental
  violations. `reference_failure_step` identifies the first definitive failure.
  The summary excludes untriggered cases from active pass and agreement counts.
- `report/rejections.csv` counts R5 and R6 once each. A missing output is untested.
  `report/summary.json` separates scenario checks from translation comparisons.

## Compare translator outputs

Freeze the English and glossary in `instructions.json` before generating candidates.
Keep the draft formulas in `report/references.json` separate. Have two reviewers
formalize the rules independently and resolve differences with the mentor before
reporting accuracy. The current pilot uses the drafts in
[trace_monitor.py](../src/maritime_nsrl/trace_monitor.py).

For each translator and trial, export a JSON object keyed by rule ID. Use the
glossary in this run. The PPO translator uses a different meaning of `home`.
Use formula strings with `!`, `&`, `|`, `->`, `X`, `U`, `F` and `G`. Use JSON
`null` only for explicit rejection. Omit missing translations. Keep original
model responses, prompts and repair attempts alongside each export.

This handwritten control should miss late interceptions because it ignores
the order of the grab and tag.

```sh
printf '%s\n' '{"R4":"G(invade -> F(intercepted))","R5":null}' > runs/pilot/control.json
.venv/bin/python -m maritime_nsrl.trace_experiment runs/control --replay runs/pilot --candidates runs/pilot/control.json
```

Replay reads the saved traces without stepping the simulator. Agreement compares
two verdicts on the same episode. Equivalence compares all nonempty finite words
over their combined propositions, including physically impossible combinations.
A blank equivalence field means unavailable or inconclusive, including when the
256-state comparison limit is reached. Invalid translations and rejections are
separate from pass/fail comparisons. Audit disagreements against raw events before
classifying translation, vocabulary, extraction, simulator or interpretation errors.

Run the experiment tests with `.venv/bin/python -m pytest -q tests/test_trace*.py`.
