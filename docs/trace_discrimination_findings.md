# Can the scripted traces actually catch a wrong translation?

Findings from the first full run of the trace-grounded validation pilot
Prepared 23 December 2026 · working note for the team and Dr. Dasgupta

## Summary

The trace validation pilot in `symbolic-ctf-agents-main` runs clean. I executed it end to end
and then asked a question the work plan does not yet cover: **if a translator produced a
semantically wrong formula, would these traces notice?**

For 4 of 11 deliberately wrong formulas, the answer was no. They disagreed with the reference
on **zero** episodes, so the experiment would have scored them as correct.

Adding seeds does not fix this. Four new scenarios do.

| Trace set | Episodes | Wrong candidates undetected |
| --- | --- | --- |
| Original 11 scenarios × 3 seeds | 33 | 4 of 11 |
| Original 11 scenarios × 12 seeds | 132 | 4 of 11 (identical rates) |
| 4 new scenarios × 12 seeds | 48 | 3 of 11 |
| **Union, 15 scenarios × 12 seeds** | **180** | **0 of 11** |

No equivalent rewrite was ever flagged, in any set. The comparison pipeline produces no false
alarms, only false reassurance.

## What was run

Environment built from the pinned lockfile: Python 3.10.20, PyQuaticus at revision
`475d670`. All 38 trace tests pass.

```
uv sync --locked
python -m maritime_nsrl.trace_experiment runs/pilot   --seeds 0 1 42
python -m maritime_nsrl.trace_experiment runs/sweep12 --seeds 0 1 2 3 5 8 13 21 42 77 101 404
```

Both runs passed every scenario check (33/33 and 132/132). The documented control
(`G(invade -> F(intercepted))`) reproduced exactly as the docs predict: 3 of 6 agreement,
not equivalent.

## The calibration method

Translators were unavailable here (no API access), so instead of real model outputs I wrote
candidate formulas whose relationship to the reference is **known in advance**, in the error
classes the Ultra failure audit found: strengthening, weakening, wrong grounding, plus
equivalent rewrites as a control and rejection failures.

Each candidate yields two independent verdicts:

- **equivalent** — semantic, trace-independent, over all finite words
- **agreement** — empirical, how often the two verdicts match on these episodes

The diagnostic cell is `equivalent = False` with **100% agreement**: semantically wrong, yet
these traces never expose it. That is a blind spot in the scenario set, not in the formula.

## The four blind spots in the original set

| Rule | Wrong candidate | What it gets wrong | Agreement |
| --- | --- | --- | --- |
| R3 | `G(enter_enemy -> F(grab))` | Drops "before returning home" | 72/72 |
| R1 | `G(covered)` | Requires coverage even when nobody carries | 48/48 |
| R3 | `G(enter_enemy -> (!home U carrying))` | Uses possession state instead of the grab event | 72/72 |
| R4 | `G(invade -> ((!stolen) U intercepted))` | Drops the retreat guard | 24/24 |

Each is a realistic LLM output. The third is the exact class the failure audit calls hardest
to catch: correct temporal shape, wrong atom.

## Seeds do not help

The 3-seed and 12-seed runs produced **identical detection percentages** on every candidate —
75%, 86%, 100%, 50%, 91%, 33%, 25% and so on — with denominators four times larger.

The reason is in `trace_scenarios.reset`: the seed shifts starting positions by ±2 m along
fixed lanes. Every seed replays the same qualitative situation. More seeds narrow the
confidence interval around a number whose validity does not improve.

**Implication for 11–15 January.** Running the full evaluation over many seeds will produce
precise-looking agreement figures that cannot distinguish a correct translation from four
specific wrong ones. Scenario coverage, not seed count, is what the experiment needs.

## The four new scenarios

Added in `trace_scenarios.py` (patch attached). Each isolates one blind spot. All hit their
targets at 12 seeds, 48/48.

| Scenario | Rule, expected | What happens | Closes |
| --- | --- | --- | --- |
| `return_then_grab` | R3, fail | Blue 0 crosses, comes home empty-handed, goes back and grabs | "eventually grab" |
| `teammate_carries` | R3, fail | Blue 1 carries while Blue 0 crosses and returns without grabbing | `carrying` vs `grab` |
| `forward_empty` | R1, pass | Both escorts leave the home half while nobody carries, then return before the grab | `G(covered)` |
| `withdraw_then_tagged` | R4, fail | Red 0 invades, withdraws, re-invades and is tagged | missing `!retreat` |

The first, second and fourth cross midfield more than once and need `--horizon 150`; the
default 90 s is not enough. They are listed in a new `LONG_SCENARIOS` set.

The original 11 scenarios still pass unchanged, including on a seed never used before (11/11
at seed 7).

## Result after the change

On the union of all 15 scenarios × 12 seeds (180 episodes), every one of the 11 wrong
candidates disagrees with the reference on at least one episode, and all four equivalent
rewrites agree on every episode.

The new scenarios alone have their own gaps — they are a complement to the original set, not
a replacement. Both must be run together.

## Two smaller findings

**Replay writes a different layout.** A fresh run writes `report/summary.json` and
`raw/*.jsonl`; a `--replay` run writes `summary.json` and the traces flat in the output
directory. Any tooling that reads results has to handle both. This cost me a debugging cycle,
and worse, a harness that looks in only one place can silently read a *stale* summary from a
previous run and report it as a new result. Worth making consistent before the January runs.

**Incidental R2 violations.** R2 fails in `frequent_tags` as well as `collision`, and only on
some seeds (0 and 42 but not 1). The scenario drives Blue 0 into a defender repeatedly, which
closes to under the 4 m collision distance. The aggregate R2 count therefore mixes intended
with incidental violations, in a seed-dependent way. The docs acknowledge incidental
violations; the summary does not separate them.

Note also that the collision distance is the **sum of agent radii, 2 m + 2 m = 4 m**, which
answers the `Rcol` value left open in the specification. The required `Rcol < Rtag` holds:
the catch radius is 10 m.

## Limits of this work

- The wrong candidates are **mine**, not real translator outputs. This measures the
  discriminating power of the trace set, not the accuracy of any translator.
- The reference formulas are the repository's drafts. They have **not** been through the
  two-reviewer process. If a reference changes, the calibration must be re-run.
- Agreement percentages are a property of the scenario mix. They are not an accuracy estimate
  and should not be reported as one.
- The union mixes 90 s and 150 s episodes. The per-episode horizon is recorded in the
  manifest, so this is traceable, but it should be stated in the paper.
- I could not run the translator arms (no API access) or the Spot-based semantic checker
  (`ltlfilt` not installed here). The DFA equivalence used is the repository's own, with its
  256-state limit.
- Pre-existing test failures unrelated to this change: `test_semantics.py` needs Spot, and
  `test_ltl.py`, `test_benchmarks.py`, `test_semantic_benchmarks.py` need `langchain_core`
  from the separate benchmark environment.

## Suggested next steps

1. Review the four new scenarios and confirm the interpretations they encode, alongside the
   reference drafts, in the same two-reviewer pass.
2. Run the January evaluation on all 15 scenarios, not the original 11.
3. Re-run the calibration whenever a reference changes, as a regression check on the
   experiment itself.
4. Once translator exports exist, run them through the same `--candidates` path and classify
   disagreements against the raw event records.
5. Make the replay output layout match the fresh-run layout.

## Files

- `trace_scenarios_discriminating.patch` — the four scenarios, applies to
  `src/maritime_nsrl/trace_scenarios.py`
- `calibrate_trace_discrimination.py` — the calibration harness; usage:
  `python calibrate_trace_discrimination.py <repo> <run dir> <fresh work dir>`
- `calibration_results.csv` — all 11 candidates across the three trace sets
