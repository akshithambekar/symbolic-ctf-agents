# Research evidence snapshot — December 6, 2026

This directory publishes the locally saved translation experiments alongside the
code. Original local files are unchanged. API credentials and provider user IDs
are redacted in exported text. `manifest.json` records original/exported hashes,
sanitization, and the archive location of each file.

## Start here

* `ctf_results.csv` / `.json`: recomputed completed NVIDIA and partial Cohere/Dots
  metrics, with explicit measured and formula/rejection denominators.
* `gpt4o_results.csv`: aggregate 90-input results for each GPT-4o pilot method.
* `readable/gpt4o-pilot-1118-v1/`: GPT-4o configuration, raw outcomes, every
  request/response attempt, summaries, cost ledger, frozen inputs and source.
* `readable/gpt4o-frozen-1118-v1/frozen.json`: exact shared prompt examples, model
  identifiers, 90 evaluation inputs/references, and prompts for both methods.
* `archives/`: individually compressed experiment directories, including source
  snapshots, raw outputs, validation evidence, figures, review sheets, and logs.

The directory name inside the archive matches the original run folder. For
example, `archives/cd-1118-v1.zip` contains the initial Cohere/Dots run, while
`cdrec-*.zip` contains recovery calls. `cds-1120-v1.zip` records the complete list
of historical roots used to count first measured outcomes. Absolute Windows paths
inside historical records are provenance; locate their final run-folder component
under `archives/` when using this snapshot on another machine.

## Keep the studies distinct

| Study | Evidence | Interpretation |
| --- | --- | --- |
| Original CTF study | Already tracked in `paper_benchmark/reference_run/` | 40 unique instructions, three trials; separate from expanded benchmark |
| Expanded NVIDIA CTF study | `w-1106-085330.zip` and its listed roots; summary CSV here | Ultra and Super VL complete, 1,080 outputs per model |
| Cohere/Dots CTF extension | `cd-1118-v1.zip`, `cdrec-*.zip`, `cds-*.zip` | 978 Cohere and 838 Dots measured outputs; incomplete |
| GPT-4o Pan-domain pilot | Readable directories above | 180 outputs; custom direct JSON vs reconstructed direct-LTL baseline; no generated Python |
| Earlier generic-prompt Pan pilot | `gold-supervisor-1117-v1.zip`, `gd*.zip` | Exploratory, not exact paper replication; see `paper_benchmark/extension/GOLD_INTERPRETATION_NOTICE.md` |
| Gemma recovery | `gf-1117-v1.zip` and listed `gr*.zip` roots | Incomplete; provider failures are not quality-zero observations |
| Flint | `flint-smoke-1122-v1.zip` | Smoke/integration checks only, not a full benchmark |
| Usage/failure audits | `audit-*.zip` and audit folders inside run archives | All actual attempts, including repairs; missing usage/cost remains unknown |

The expanded CTF comparison evaluates a restricted-AST LTLCodeGen **code adapter**,
custom JSON translation, and IBM's template adapter under finite-trace semantics.
The separate GPT-4o pilot uses infinite-trace Spot equivalence and a **direct-LTL
baseline** reconstructed from the public LTLCodeGen repository. Do not identify
these two comparators as the same method or pool their scores.

CTF reference agreement remains subject to reference review and grounding
limitations. Some preserved exploratory experiments are superseded or incomplete;
their presence in this archive is not an endorsement of their conclusions.

## What is not duplicated

Virtual environments, caches, model weights, Git object databases, simulator
assets, and downloaded Spot installation packages are excluded. Bulk third-party
Pan training/human/synthetic corpus downloads are not republished here; evaluated
examples and pilot inputs remain in the frozen experiment. Source manifests,
hashes, dataset revision and upstream links identify the external originals:

* Pan source: https://github.com/UM-ARM-Lab/Efficient-Eng-2-LTL,
  revision `7c778144c6bfcfecd14b3df5fbb6a40d2e15fd17`.
* LTLCodeGen: https://github.com/ExistentialRobotics/LTLCodeGen,
  revision `b5eb6a19769c3b06c5757136bef3bd444533e328`.

Large archives, if split, end in `.zip.part01`, `.zip.part02`, etc. Concatenate
parts in numeric order to reconstruct their ZIP before extracting. Individual
archives are verified before export. This is an evidence snapshot, not a claim
that historical source paths are runnable without restoring dependencies.
