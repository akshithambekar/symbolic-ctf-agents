# Generative neuro-symbolic AI for multi-agent capture the flag

This repository explores how natural-language strategies can guide reinforcement
learning agents in PyQuaticus Maritime Capture the Flag. It connects English
instructions to validated linear temporal logic (LTL) specifications, then uses
those specifications during PPO training and evaluation.

## Research question and goal

**Research question:** Can validated LTL specifications derived from natural-language
strategies improve rule compliance and capture performance for reinforcement
learning agents, compared with PPO that does not use symbolic guidance?

The proof-of-concept goal is to run the full pipeline from an English instruction
through LTL validation to agent behavior in PyQuaticus. The initial evaluation
focuses on 1v1 capture-the-flag against static, patrolling, and reactive opponents.
The repository also supports shared-policy team experiments with up to three
agents per side, where we can study role constraints and coordination.

The code supports guided and unguided training comparisons, plus team experiments
with optional reward shaping, temporal-state observations, and a predictive safety
shield. These are experimental controls, not evidence that symbolic guidance
improves performance. In particular, reliable captures against a full-speed
reactive opponent remain an open problem. See [research progress](docs/PROGRESS.md)
and the [RL pipeline guide](docs/RL_PIPELINE.md) for scope and known limits.

## Scripted 3v3 experiments

[Run the trace validation pilot](docs/TRACE_VALIDATION.md) to record scripted
episodes, inspect event timelines and compare finite-trace LTL formulas offline.

## Translator benchmarks and research evidence

The [paper benchmark](paper_benchmark/README.md) preserves the original CTF
translation workflow and its expanded model studies. It is separate from the
active `benchmarks/` and `translators/` implementations and uses its own Python
environment and dependency pins; do not install its requirements into the RL environment.

- [Results, raw outputs, prompts, costs, and provenance](research_results/2026-12-06/README.md)
- [GPT-4o pilot prompts and frozen examples](research_results/2026-12-06/readable/gpt4o-frozen-1118-v1/frozen.json)
- [Draft LTL manuscript](paper_benchmark/manuscript_draft_20261122/main.tex)
- [Original Maritime source archive](project_archive/README.md)

The CTF code-generation adapter and the GPT-4o direct-LTL baseline are different
methods. Completed, incomplete, and exploratory studies retain their original
labels; archived results are evidence, not live benchmark status. Source archives
are historical snapshots, not replacements for the active package.

## Setup

Install Git and [uv](https://docs.astral.sh/uv/), then run from this repository:

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked mctf --help
```

Python 3.10.20 and the simulator revision are pinned. `uv.lock` records resolved
dependencies. The simulation install excludes the unused native MOOS bridge and
retains the Apple Silicon SciPy constraint from our existing demo setup.

The full root test suite also exercises the separate translator implementations.
Those tests require the dependencies in `benchmarks/requirements.txt` and
`translators/ltl_codegen/requirements.txt`, plus Spot on a POSIX platform (see
[semantic-checker setup](benchmarks/SEMANTICS.md)). On Windows, run the
Spot-dependent tests in WSL. Docker integration tests remain opt-in. The paper
benchmark has its own test environment and must not be installed into the RL lock.

## Run a 1v1 experiment

Translate a supported English strategy to LTL and validate the saved
specification:

```bash
uv run --locked mctf translate strategies/capture.txt --output runs/capture.json
uv run --locked mctf validate runs/capture.json
```

The default offline translator accepts only the controlled-English clauses in
`src/maritime_nsrl/translation.py`. For other wording, the CLI can call an
OpenAI-compatible chat-completions endpoint and validate the returned formula.
Set `LTL_API_KEY` and pass a model name. Use `--base-url` for a compatible service
that does not use the default OpenAI endpoint:

```bash
LTL_API_KEY=your-key uv run --locked mctf translate strategies/capture.txt \
  --backend llm --model your-model --output runs/capture-llm.json
```

Validation checks formula syntax, known propositions, and satisfiability over
possible labels. It does not establish that the formula preserves the instruction's
meaning or that the simulator can satisfy it.

Train a baseline and a guided policy from the same specification, then evaluate
both against the standard opponents:

```bash
uv run --locked mctf train --spec runs/capture.json --output runs/baseline --steps 16384
uv run --locked mctf train --spec runs/capture.json --output runs/guided --steps 16384 --guided
uv run --locked mctf evaluate runs/baseline/policy.zip --output runs/baseline/evaluation.csv --episodes 20
uv run --locked mctf evaluate runs/guided/policy.zip --output runs/guided/evaluation.csv --episodes 20
uv run --locked mctf plot runs
```

Evaluation covers static, patrol, and chase opponents with held-out seeds. Compare
captures, common task reward, and violations. Guided returns include extra rewards.
Run these commands with fresh output names. Training and evaluation refuse to
overwrite existing runs. `runs/` is gitignored.

Every standard local training command starts TensorBoard on `127.0.0.1` and
prints its URL. The server stops when training exits; event files remain in the
run's `tensorboard/` directory. To view them later, run:

```bash
uv run tensorboard --logdir runs/baseline/tensorboard --host 127.0.0.1
```

Set `--eval-interval` (policy transitions, default 10000), `--eval-episodes`
(default 5), and `--eval-seed` (default 10000) to control deterministic periodic
evaluation. Evaluation uses a separate environment. Training metrics use the
latest 100 completed games. Solve rate means that the mission's temporal formula
is satisfied. Steps per success counts policy decisions and appears after the
first successful game. The valid action rate checks the action space, so it is
normally 100%. Shielded team runs also show acceptance, substitutions, and
deadlocks. PPO diagnostics appear after an update.

You can supply training options in a JSON configuration file. Keys use the CLI
option names with underscores. Command-line values override file values. Boolean
flags can be enabled from the command line:

```json
{"spec": "runs/capture.json", "output": "runs/example", "opponent": "static", "episodes": 50000, "eval_interval": 10000}
```

Save it as `training.json`, then run `uv run mctf train --config training.json`.
Use `train-team` and its team options for shared-policy runs. For a headless
remote job, add `--no-tensorboard-server`; event logging remains enabled. Copy
the run's event directory locally, then use the TensorBoard command above.

For a patrol curriculum, initialize from a compatible guided checkpoint:

```bash
uv run --locked mctf train --spec runs/capture.json --output runs/patrol --opponent patrol --guided --resume runs/guided/policy.zip
```

Resume retains policy/optimizer weights and starts fresh environments and logs.
It does not restore an interrupted run exactly.

## Run a team experiment

The team wrapper supports 1v1, 2v2, and 3v3 runs with a shared PPO policy. Turn
off reward shaping and temporal-state observations for an unguided comparison.
Enable the optional predictive shield with `--shield`:

```bash
uv run --locked mctf train-team --spec runs/capture.json --output runs/team-baseline --team-size 3 --no-reward-shaping --no-temporal-state
uv run --locked mctf train-team --spec runs/capture.json --output runs/team-guided --team-size 3
uv run --locked mctf evaluate-team runs/team-guided/policy.zip --output runs/team-guided/evaluation.csv
```

Team evaluation defaults to the fixed standard arena and the three scripted
opponents. Use `--legacy-geometries` only to repeat earlier geometry comparisons.
`--shield` enables the predictive bounds gate; `--role-constraint` explicitly adds
no-tag and designated-defender constraints to the monitored mission. Those role
constraints are not enforced by the bounds gate.

Team continuation retains the saved arena settings and PPO state, and starts new
environments and logs. Resume a team checkpoint with `train-team`.

### Train across opponents and starting positions

Save this distribution as `runs/training-distribution.json`. The trainer samples
an opponent and a start mode at the beginning of each episode. Higher weights
make an entry more likely to be sampled.

```json
{
  "opponents": [
    {"id": "static", "scripted": "static", "weight": 1},
    {"id": "patrol", "scripted": "patrol", "weight": 1},
    {"id": "chase", "scripted": "chase", "weight": 1},
    {"id": "first-policy", "checkpoint": "team-baseline/policy.zip", "weight": 2}
  ],
  "start_modes": {"standard": 1, "varied": 2}
}
```

Use the scripted entries to bootstrap a pool. To add a learned opponent, use a
trusted team checkpoint with the same team size, standard waypoint actions, and
temporal-state observations disabled. Keep its saved configuration beside it.
Relative checkpoint paths start at the distribution file's directory.
For 1v1 training, you can also use an unguided seven-action checkpoint such as
`runs/ppo-nov/training/policy.zip`.

```bash
uv run --locked mctf train-team --spec runs/capture.json \
  --training-distribution runs/training-distribution.json \
  --output runs/team-mixed --team-size 3 --seed 101
```

This mode uses the standard 160 × 80 m research arena and a shared policy with
game-state observations. The mission specification supplies the monitor for
reporting. The policy trains on the capture reward and any configured physical
safety penalties. The `varied` mode changes legal starting positions and
headings. The `--opponent` flag selects the scripted opponent for periodic
TensorBoard evaluation.

Find the sampled opponent, start mode, and seeds in
`training_episode_metrics.jsonl`. The run's `config.json` records the weights,
checkpoint paths, and hashes of the policies and their configuration files.
To continue a mixed run, pass the same
distribution with `--resume`. The new run starts its episode sequence from its
own `--seed`.

## Inspect behavior

```bash
uv run --locked mctf watch oracle --opponent static --team-size 1
uv run --locked mctf watch runs/guided/policy.zip --opponent patrol
uv run --locked mctf watch oracle --headless --record runs/oracle-replay --max-frames 30
```

The viewer uses PyQuaticus rendering. Desktop viewing needs a graphical session;
headless recording writes frames and replay data into a fresh directory.

## Project map

| Path | Purpose |
| --- | --- |
| `src/maritime_nsrl/` | RL environments, logic, translation, training, evaluation, viewer |
| `tests/` | Logic semantics, provenance, simulator behavior, PPO integration |
| `strategies/` | Supported controlled-English examples |
| `translators/` | English-to-LTL implementations, separate from PPO |
| `benchmarks/` | Translation smoke test and Spot semantic checker |
| [RL contract](docs/RL_PIPELINE.md) | Observations, actions, rewards, semantics, rule differences |
| [Progress](docs/PROGRESS.md) | Imported scope, recorded outcomes, remaining work |
| [Game rules](docs/GAME_RULES.md) | Official competition gameplay summary |
| [References](docs/DOCUMENTS.md) | External resources |

The English-to-LTL translator benchmark is a separate workflow with its own
dependencies and evaluation setup. Follow the [benchmark README](benchmarks/README.md)
to run its smoke test or compare translator implementations.

The research environments use full simulator state, waypoint actions, and short
first-capture episodes. Review the RL contract before treating them as competition
agents or changing their observation/action interfaces.
