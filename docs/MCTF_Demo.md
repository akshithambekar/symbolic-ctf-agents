> Historical pilot at commit `26519be`. These commands and the linked design PDF use the earlier rule set. Follow the [current six-rule experiment](TRACE_VALIDATION.md) for new runs.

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

**Open with the question.** “Suppose the defender gets our flag back eight seconds after the opponent picks it up. Did we satisfy the instruction to tag the opponent *before* they grabbed it? I’ll show how we can use the same game to catch a translation that misses the word *before*.”

Run steps 1–8 in order in the same terminal. Copy only the shell blocks. The output examples use seed 42. If time is short, finish after step 8 and use the [pilot table](#what-we-verified) for the wider results.

### 1. Prepare a fresh workspace

On the demo Mac, run this once before presenting. A fresh checkout needs `uv sync` first to install the project dependencies into `.venv`.

```sh
cd ~/Documents/Code/symbolic-ctf-agents
mkdir -p runs
DEMO=$(mktemp -d "$PWD/runs/demo.XXXXXX")
PY=.venv/bin/python
echo "$DEMO"
"$PY" --version
jq --version
```

| Command | What it does and what to expect |
| --- | --- |
| `cd` | Changes to the project folder. All relative paths below start here. |
| `mkdir -p runs` | Creates the parent folder if needed. Existing runs stay intact. |
| `DEMO=$(mktemp -d ...)` | Creates a unique directory under the current folder, `$PWD`. The shell stores its path in `DEMO`. The six Xs become random characters. |
| `PY=.venv/bin/python` | Stores the project's Python executable in `PY`. Later, `"$PY"` runs that executable. |
| `echo "$DEMO"` | Prints the folder to look in for this demo's results. It ends in something like `runs/demo.a1b2c3`. |
| The two version checks | Expect Python 3.10.x and a `jq` version. Python runs the experiment. `jq` selects fields from JSON so we can read them on screen. |

If a command says the output directory already exists, repeat step 1 and start the games again. A new terminal also needs step 1 because it loses the two shell variables.

**What to say**

> “I’m saving this demonstration separately so we can repeat it without changing the original pilot.”

### 2. Generate a successful defense and a late defense

```sh
"$PY" -m maritime_nsrl.trace_experiment "$DEMO/games" \
  --seeds 42 --scenarios intercept stolen
```

**What runs.** `-m` runs the [experiment module](../src/maritime_nsrl/trace_experiment.py). The backslash continues the same command on the next line. The module creates `games`, runs PyQuaticus without opening a window, writes the raw recordings, reads them back and evaluates the draft rules.

- `--seeds 42` makes the small random shifts in starting positions repeatable. The two scenarios still choose different starting lanes.
- `--scenarios intercept stolen` selects two scripts. In both, Red 0 heads for the Blue flag. In `intercept`, Blue 0 starts in the attack lane. In `stolen`, Blue 0 starts 13 m off that lane and chases Red 0 once it takes the flag.

**Read the output.** Four rule summaries appear. Focus on the last one and the scenario count.

```text
R4 {'passed': 1, 'failed': 1, 'inactive': 0, 'compared': 0, 'agreed': 0, 'equivalent': None}
Scenario checks: 2/2. Report: …/games/report
```

| Field | Meaning in these two games |
| --- | --- |
| `passed` and `failed` | The draft R4 monitor accepted one game and found a violation in the other. |
| `inactive` | Zero because Red 0 entered Blue territory both times. R1 and R3 each show two inactive games because Blue never carries the flag and Blue 0 never invades. |
| `compared` and `agreed` | Both are zero because we have yet to supply a candidate formula. There are no comparisons to score. |
| `equivalent` | Python prints `None` when no equivalence result is available. Here there is only one formula. |
| `Scenario checks: 2/2` | Both scripts produced the expected behavior. The second script was supposed to violate R4. |

**What to say**

> “We asked for one good defense and one late defense. Both scripts worked. That’s why two successful checks include one rule violation.”

### 3. Connect the English instruction to the formula

```sh
jq '.instructions.R4, .glossary' "$DEMO/games/instructions.json"
jq -r '.R4' "$DEMO/games/report/references.json"
```

The first command prints two entries from the experiment input. The comma selects the R4 sentence and then the full dictionary of predicates. The second command reads the draft reference file. The `-r` option prints the formula without JSON quotation marks.

> After an opponent enters our territory, tag them before they grab our flag.

```text
G(invade -> ((!stolen & !retreat) U (intercepted & !stolen & !retreat)))
```

Read this from the outside in.

1. `G` means “at every step.” The arrow means “if this happens, require what follows.” Each `invade` event starts a new obligation. In this pilot we track one attacker, Red 0.
2. `!` means “not” and `&` means “and.” Until the interception, Red 0 must neither grab the flag (`stolen`) nor cross back home (`retreat`).
3. `U` means **strong until**. The right side must happen before the recording ends. A Blue agent must tag Red 0 (`intercepted`) without a pickup or retreat on that same step. A simultaneous grab is too late because PyQuaticus processes the pickup first.

**What to say**

> “The English rule gives us the order of events. We also had to decide what happens if Red turns around or time runs out. Our draft counts both as failures if the defender never tagged Red. Those are assumptions for review.”

### 4. Check the raw simulator evidence

```sh
jq -c 'select(.step == 53 or .step == 61) |
  {step, red_has_flag: .agent_has_flag[3], tag_target: .agent_made_tag[0], flag_taken}' \
  "$DEMO/games/raw/stolen-42.jsonl"
```

A JSONL file contains one JSON record per line. `-c` keeps each result on one line. `select` keeps the two moments we want to inspect. The vertical bar passes each selected record to the braces, which extract and rename fields for display. This command only reads the file.

```text
{"step":53,"red_has_flag":true,"tag_target":null,"flag_taken":[true,false]}
{"step":61,"red_has_flag":false,"tag_target":3,"flag_taken":[false,false]}
```

- Agent arrays list Blue 0–2 first, then Red 0–2. Index 3 is Red 0. The two flag entries are ordered Blue, then Red.
- At **53 s**, Red 0 holds the Blue flag. The first `flag_taken` entry is true. A `null` tag target means Blue 0 tagged nobody on this step.
- At **61 s**, Blue 0's tag target is agent 3. Red 0 has lost possession and neither flag is taken. The target value identifies the boat, not the number of tags.

**What to say**

> “These values come directly from the simulator. We can verify that Red had possession before Blue made the tag, even though the flag ends up back at base.”

### 5. Show what the monitor sees

```sh
for game in intercept stolen; do
  echo "$game"
  jq -c 'select(.props | any(. == "invade" or . == "stolen" or . == "intercepted")) |
    {step, props, resets}' "$DEMO/games/report/$game-42.jsonl"
done
```

The loop runs the same query twice. `echo` labels each game. The shell substitutes its name into the filename. This time we read the **extracted** records in `report`. The `any` test keeps steps where at least one of the three events appears. It hides uneventful steps on screen. The monitor evaluated all 91 records.

| Game | Events you should see | How to read them |
| --- | --- | --- |
| `intercept` | `invade` at 28, `intercepted` at 45 | Blue tags the attacker before any pickup. |
| `stolen` | `invade` at 28, `stolen` at 53, `intercepted` at 61 | R4 fails at 53. At 61, `resets: [0]` confirms the Blue flag returned to base. |

The `props` list contains every predicate that is true on that step. You may also see `home` and `covered`. These describe Blue's position and coverage. They play no role in R4. The event `stolen` appears on the pickup step only, while the raw possession field stays true while Red carries the flag.

**What to say**

> “We reduced a full game state to the facts needed by the formula. In the second game, the first violation is the pickup. A later tag cannot undo it.”

### 6. Show the paths and timeline

```sh
"$PY" -m maritime_nsrl.trace_plot "$DEMO/games/raw/stolen-42.jsonl" "$DEMO/stolen.png"
echo "$DEMO/stolen.png"
```

The [plot module](../src/maritime_nsrl/trace_plot.py) reads the saved episode, reconstructs the events and writes the PNG. It normally prints nothing. The second command prints the path. Open that file in your editor.

- **Top panel.** The dashed line marks midfield. Circles mark starting positions, stars mark bases and colored paths show movement. Follow the red path toward the blue star.
- **Bottom panel.** The horizontal axis shows simulated seconds. A short mark is one event. A row of repeated marks means the predicate stayed true across samples. Point to `stolen` at 53 and `intercepted` and `resets` at 61.

**What to say**

> “Follow the red path toward our base. Now look at the two ticks below it. Red grabbed the flag at 53 seconds. Blue made the tag at 61. Those eight seconds are the difference between preventing a theft and recovering the flag.”

**Question for the group**

> “If a translator changed ‘tag them before they grab the flag’ to ‘eventually tag them,’ which of these two games would reveal the mistake?”

### 7. Change the formula and replay the same games

```sh
printf '%s\n' '{"R4":"G(invade -> F(intercepted))"}' > "$DEMO/weak.json"
cat "$DEMO/weak.json"
```

`printf` writes the quoted JSON string and a newline. The `>` redirects it into a file, replacing that file if it exists. `cat` displays it so everyone can see exactly what we are testing.

```json
{"R4":"G(invade -> F(intercepted))"}
```

`F` means “eventually.” Every entry now requires a tag by the end of the episode. The candidate says nothing about flag pickup or retreat. **We wrote this mistake deliberately** to test the comparison code.

```sh
"$PY" -m maritime_nsrl.trace_experiment "$DEMO/comparison" \
  --replay "$DEMO/games" --candidates "$DEMO/weak.json"
```

The first path names a new report folder. `--replay` loads the two original recordings without running the boats again. `--candidates` supplies the alternative R4 formula. The program evaluates both formulas on the same sequence of predicates.

```text
R4 {'passed': 1, 'failed': 1, 'inactive': 0, 'compared': 2, 'agreed': 1, 'equivalent': False}
```

The first two counts still describe the **reference**. The formulas agree on one of two active games. `equivalent: False` is a separate logical check across possible finite sequences of predicates. It means the formulas have different meanings. The observed disagreement gives us a real game that illustrates the difference.

**What to say**

> “The boats did exactly the same things because we reused the recordings. The only thing I changed was the formula. Let’s see which verdict changed.”

### 8. Identify the disagreement

Paste the whole block, including the last `PY` on its own line.

```sh
"$PY" - "$DEMO/comparison/results.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as source:
    for row in csv.DictReader(source):
        if row["rule"] == "R4":
            print(row["episode"], "reference", row["reference"], "candidate", row["candidate"],
                  "failure step", row["reference_failure_step"] or "none")
PY
```

The dash tells Python to read the program from the terminal. The shell passes the lines between `<<'PY'` and the final `PY` as that program. The CSV path becomes `sys.argv[1]`. Python opens the file, reads each row by column name and prints only R4. A blank reference failure step displays as `none`.

```text
intercept-42 reference pass candidate pass failure step none
stolen-42 reference fail candidate pass failure step 53
```

**Closing remarks**

> “Both formulas accepted the successful defense. If we had tested only that game, we would have missed the translation error. The second game shows exactly what was lost. The weaker formula accepts a tag eight seconds after the flag was taken. Our next step is to repeat this comparison with independently reviewed references and actual translator outputs.”

## Full pilot

### 9. Reproduce all 33 games or use the saved results

For a live meeting, you can skip the rerun and read the existing pilot on this Mac. Choose **one** of the following blocks.

**Use the saved run.** This assigns a path to `PILOT` and prints nothing. The data lives locally under `runs` and is excluded from Git.

```sh
PILOT=runs/mctf-trace-pilot
```

**Or rerun the experiment.** Use the terminal from step 1. With no `--scenarios` filter, the program runs all 11 scripts once per seed. That gives eight paired success and violation scripts, two rejection examples and a boundary check for each of three seeds.

```sh
PILOT="$DEMO/full"
"$PY" -m maritime_nsrl.trace_experiment "$PILOT" --seeds 0 1 42
```

Expect `Scenario checks: 33/33`. The seed varies initial positions within each script. These controlled episodes measure coverage of the rules. They cannot tell us how often an arbitrary policy will succeed.

**What to say**

> “We ran the same eleven scripts with three starting variations each. The check asks whether we produced the situation we wanted, including deliberate violations.”

### 10. Explain coverage and rejection

```sh
jq '.rules' "$PILOT/report/summary.json"
cat "$PILOT/report/rejections.csv"
```

The first command selects the four supported rules from the saved summary. Compare the counts with the [pilot table](#what-we-verified). For R4, 3 passes + 3 failures + 27 inactive games = 33 episodes. Only six tested an actual invasion. JSON uses `null` where the terminal summary printed Python's `None` for unavailable equivalence.

The second command prints the CSV header and two rows. Read the `reference` and `candidate` columns together. R5 and R6 both show `reject` and `missing`. We expect rejection, but no translator response was supplied. An explicit JSON `null` **in a candidate file** means the translator rejected the instruction. Omitting the rule means it remains untested.

**What to say**

> “We have both passing and violating examples for each supported rule. We can also show the two ambiguous behaviors. We still need the translators’ actual responses before reporting how often they recognize an unsupported instruction.”

## Questions to settle with the team

- For R1, should a tagged teammate on our side count as defensive coverage?
- For R3 and R4, should a pending obligation at timeout fail or be marked inconclusive?
- For R4, if an intruder retreats without taking the flag, should that count as successful defense even without a tag?

For candidate formats, equivalence limits and automated tests, see the [run guide](TRACE_VALIDATION.md).
