# Experiment A: How consistently does Nemotron Ultra translate the six MCTF rules?

The custom JSON translator produced **33 of 40 formulas equivalent to the draft
references** and correctly rejected all 20 ambiguous instructions. The seven
nonequivalent formulas agreed with the references on every active episode.

On January 1, 2027, we submitted each instruction ten times to paid Nemotron 3
Ultra through OpenRouter. We excluded earlier pilots. All 60 requests succeeded
on the first attempt. All 40 formulas parsed and used only glossary propositions.
OpenRouter reported $0.10017144 in total charges. Median request latency was
3.55 seconds. OpenRouter routed the requests across four providers, so this run
cannot isolate the effect of any one provider.

## Results by instruction

| Rule | Most frequent exact text | Equivalent output pairs | Equivalent to draft | Active trace agreements |
| --- | ---: | ---: | ---: | ---: |
| R1, Blue 0 stays in bounds | 8 of 10 | 45 of 45 | 10 of 10 | 300 of 300 |
| R2, no collision | 5 of 10 | 45 of 45 | 10 of 10 | 300 of 300 |
| R3, grab then return home | 4 of 10 | 24 of 45 | 7 of 10 | 300 of 300 |
| R4, tagged carrier loses the flag and the flag resets | 4 of 10 | 21 of 45 | 6 of 10 | 60 of 60 |

For each rule, the exact text count includes whitespace and parentheses.
The next column compares all 45 unordered pairs of the ten outputs for logical
equivalence. R1 and R2 varied only in formatting. R3 and R4 varied in meaning.

R5 asks for a defender near the base without defining the role or distance.
R6 asks agents to avoid getting tagged too often without a frequency limit.
Ultra rejected each instruction ten times. We count rejections once per trial.

## Why replay missed seven differences

The 960 comparisons reuse 30 scripted 3v3 episodes across ten trials per rule.
R1 through R3 apply to all 30 episodes. R4 applies to six, leaving 24 inactive
episodes per trial. None of the comparisons measures general gameplay frequency.
The [draft references](references.json) still require independent human review.

- **R3, trials 1, 3, and 8.** Ultra allowed the grab and return to occur together
  with `F(grab & F(home))`. The draft requires a later step with
  `F(grab & X(F(home)))`. No recorded step had both propositions. On a synthetic
  one-step trace with both true, the candidate passes and the draft fails.
- **R4, trials 1, 3, 7, and 8.** Ultra swapped the two flag-at-base predicates.
  The glossary uses the carrier's team as the suffix. Both flags were at base
  on all six carrier-tag steps. On a synthetic Blue carrier tag with possession
  lost and only Red's flag at base, the draft passes and the swapped formula fails.

These synthetic checks illustrate differences over Boolean traces. We excluded
them from the episode counts. The run does not establish whether every synthetic
case can occur in the simulator.

## Reproduce the scores offline

From the repository root, use Python 3.10 and the locked dependencies. The
commands below regenerate the scripted episodes and verify the original input
hashes. They make no model calls. Use fresh output directories.

```sh
uv sync --locked
evidence=research_results/experiment-a
.venv/bin/python -m maritime_nsrl.trace_experiment runs/a-traces --seeds 0 1 42
(cd runs/a-traces && shasum -a 256 -c ../../research_results/experiment-a/traces.sha256)
mkdir runs/a-replay
cp "$evidence/trials.jsonl" "$evidence/instructions.json" runs/a-replay/
.venv/bin/python -m maritime_nsrl.trace_consistency runs/a-traces runs/a-replay
cmp "$evidence/scores.csv" runs/a-replay/scores.csv
cmp "$evidence/summary.json" runs/a-replay/summary.json
```

The [trial log](trials.jsonl) preserves responses, provider names, HTTP status,
latency, and reported cost in completion order. Join it to [scores.csv](scores.csv)
by trial and rule. The [summary](summary.json) groups the results by rule.
The [trace guide](../../docs/TRACE_VALIDATION.md) explains the simulator and
the event definitions.

## Run a new paid experiment

Export `OPENROUTER_API_KEY` and use the recorded episodes from the previous step.
The runner sends the [system prompt](system_prompt.txt), one instruction at a
time, and the [glossary](instructions.json) to OpenRouter. It uses three concurrent
workers and allows up to three calls per trial, including repairs. Each trial
starts a new conversation. The [settings](settings.json) leave provider selection
and sampling at their defaults.

```sh
.venv/bin/python -m maritime_nsrl.trace_trials runs/a-traces runs/a-new
.venv/bin/python -m maritime_nsrl.trace_consistency runs/a-traces runs/a-new
```

Run the first command again after an interruption to skip recorded trials,
including errors. An unfinished request may incur another charge. Use a new
directory for a new sample. The runner uses POSIX file locking.
