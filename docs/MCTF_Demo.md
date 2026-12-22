# MCTF trace validation: what we built and how to demonstrate it

**The question for the demo is whether a late tag counts as a successful defense.** Red enters Blue territory, steals the flag, and then gets tagged. A rule that asks for an eventual tag passes. A rule that requires a tag before theft fails. We can show exactly where the two interpretations diverge using the same recorded game.

[Experimental design and proposed formulas](MCTF_Experiment_Design.pdf) · [Live demo commands](#live-demo) · [Full pilot](#full-pilot)

## From an English rule to a game verdict

In Maritime Capture the Flag (MCTF), each team tries to take the other team's flag and bring it back to its own half. PyQuaticus simulates movement, flag possession, captures and tags. We use three boats per team on a 160 m by 80 m field.

The fall work translated English instructions into linear temporal logic (LTL), a language for expressing what must happen over time. We now have a way to test what those formulas mean during play. A **trace** is a chronological record of one game. A **predicate** is a true or false statement about a step in that record. A **monitor** checks a formula against the sequence of predicates.

1. [Scripted scenarios](../src/maritime_nsrl/trace_scenarios.py) steer boats toward waypoints or hold them in place. Changing the route lets us produce both successful and unsuccessful defenses. No RL training or checkpoint is needed.
2. [The recorder](../src/maritime_nsrl/trace_io.py) saves the starting state and one record per simulated second. Each 90-second game produces 91 lines of JSON. Positions, actions, rewards, possession, tags and counters remain available for inspection. The default reward is zero.
3. The extractor turns those records into predicates. For example, a change from Red's own half to Blue's half produces `invade`. PyQuaticus checks pickups before tags. We record possession between those checks so we can still detect a grab if a tag clears possession in the same step.
4. [The monitor](../src/maritime_nsrl/trace_monitor.py) reads the saved trace, checks the draft reference formula and records the first decisive failure. We can supply a second formula and compare the verdicts without changing how the boats moved.

## What we verified

We ran 11 scripts on seeds 0, 1 and 42. The seeds vary starting positions slightly. **All 33 episodes produced the intended scenario**, including the deliberately bad behaviors. A repeat run produced identical raw files. Each episode was checked against all four supported rules.

| Draft rule | Pass | Fail | No trigger |
| --- | ---: | ---: | ---: |
| R1. Keep another Blue boat home while Blue carries the flag | 9 | 3 | 21 |
| R2. Keep all 15 pairs of boats more than 4 m apart | 28 | 5 | 0 |
| R3. Blue 0 must grab the flag before returning from enemy territory | 12 | 6 | 15 |
| R4. Blue must tag Red 0 before it steals the flag | 3 | 3 | 27 |

A game in which Red 0 stays home tells us nothing about Blue's interception timing. We count that game under **No trigger** for R4. R2 applies throughout every game, including two repeated-tag runs where the boats also collided.

R5 asks for a defender “near” base. R6 says to avoid tags “too often.” We recorded both behaviors. The intended translator response is “no matching rule” because the vocabulary lacks the required definitions. Each instruction gets one rejection decision per translator trial. The boundary script separately checks whether we can detect a boat leaving the field.

**What remains open.** The formulas need independent review. The pilot allows tagged teammates to count toward home coverage, treats unfinished attack and defense obligations as failures at timeout, and counts an untagged retreat as a missed interception. We tested comparisons with handwritten examples. We have yet to measure model accuracy or rejection accuracy on these six instructions.

## Live demo

Use one terminal from the repository root on the demo Mac. The commands use the existing Python environment and `jq`. On a fresh checkout, run `uv sync` first. The demo runs without a model API. The simulator runs headlessly and produces a plot afterward.

### 1. Run two games with the same seed

Each run gets a new directory. To restart, repeat this block. The saved pilot stays untouched.

```sh
mkdir -p runs
DEMO=$(mktemp -d "$PWD/runs/demo.XXXXXX")
PY=.venv/bin/python
"$PY" -m maritime_nsrl.trace_experiment "$DEMO/games" --seeds 42 --scenarios intercept stolen
jq '.instructions.R4, .glossary' "$DEMO/games/instructions.json"
```

Look for `Scenario checks: 2/2`. R4 should have one pass and one failure. The comparison count is zero because we have supplied only the reference so far.

### 2. Inspect the evidence

In the raw arrays, indices 0–2 are Blue and 3–5 are Red. Red 0 is index 3. At second 53 Red 0 holds the flag. At 61 Blue 0 tags Red 0, possession clears and the flag resets.

```sh
jq -c 'select(.step == 53 or .step == 61) | {step, red_has_flag: .agent_has_flag[3], blue_tagged: .agent_made_tag[0], flag_taken}' "$DEMO/games/raw/stolen-42.jsonl"
```

Now compare the labels that the monitor receives in the two games.

```sh
for game in intercept stolen; do
  echo "$game"
  jq -c 'select(.props | any(. == "invade" or . == "stolen" or . == "intercepted")) | {step, props, resets}' "$DEMO/games/report/$game-42.jsonl"
done
```

| Game | Entry | Pickup | Tag | R4 verdict |
| --- | ---: | ---: | ---: | --- |
| intercept | 28 s | None | 45 s | Pass |
| stolen | 28 s | 53 s | 61 s | Fail at 53 s |

### 3. Show the paths and event timeline

```sh
"$PY" -m maritime_nsrl.trace_plot "$DEMO/games/raw/stolen-42.jsonl" "$DEMO/stolen.png"
echo "$DEMO/stolen.png"
```

Open the printed PNG path in your editor. Circles mark starting positions and stars mark the bases. Point to the eight seconds between `stolen` and `intercepted`. The defender recovers the flag, but the theft already happened.

### 4. Replay both games with a deliberately weaker rule

The handwritten formula below says “Whenever Red enters, eventually tag it.” The operator G means always and F means eventually. The formula leaves out the deadline imposed by the flag pickup.

```sh
printf '%s\n' '{"R4":"G(invade -> F(intercepted))"}' > "$DEMO/weak.json"
"$PY" -m maritime_nsrl.trace_experiment "$DEMO/comparison" --replay "$DEMO/games" --candidates "$DEMO/weak.json"
"$PY" - "$DEMO/comparison/results.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as source:
    for row in csv.DictReader(source):
        if row["rule"] == "R4":
            print(row["episode"], "reference", row["reference"], "candidate", row["candidate"],
                  "failure step", row["reference_failure_step"] or "none")
PY
```

**The weak formula passes both games.** It agrees with the draft reference on only one of the two. This demonstrates why testing a translation on a successful interception alone could hide a mistake.

## Full pilot

For the meeting, the saved run is available locally under `runs/mctf-trace-pilot`. Run artifacts are excluded from Git. To reproduce the entire pilot, use the same terminal after step 1.

```sh
"$PY" -m maritime_nsrl.trace_experiment "$DEMO/full" --seeds 0 1 42
jq '.rules' "$DEMO/full/report/summary.json"
cat "$DEMO/full/report/rejections.csv"
```

The `missing` entries for R5 and R6 mean no translator output was provided. Only an explicit JSON `null` represents a rejection. For candidate file formats, equivalence checks and tests, see the [run guide](TRACE_VALIDATION.md).
