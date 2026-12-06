# Original Maritime implementation

`maritime-nsrl/` preserves the original local Python project as a separate source
snapshot alongside this branch's active implementation and translator benchmark.
It includes RL/environment integration, temporal monitoring, guidance/shielding,
translation, visualization, experiment scripts, tests, strategies and dependency
definitions. `SOURCE_SNAPSHOT.json` records exact hashes of the copied files.

This archive is not merged into the root package. Follow its own README to use it
in a separate Python environment. Historical benchmark translation source is also
preserved under `paper_benchmark/reference_run/source/`.

API keys, virtual environments, simulator/vendor checkouts, trained policy files,
and generated experiment runs are not included. Existing local data is unchanged.
