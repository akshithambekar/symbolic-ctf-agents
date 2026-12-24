# MCTF Safety Constraint Verification

## Objective

Implement and verify the eight hard safety constraints (S-1–S-8) defined in Section 4 of the MCTF environment specification using Linear Temporal Logic over finite traces (LTLf).

## Unit Test Results

| Test category | Tests | Passed |
|---|---:|---:|
| Constraint catalog validation | 1 | 1 |
| Syntax verification | 8 | 8 |
| Finite-trace semantic verification | 18 | 18 |
| Conditional constraint verification | 3 | 3 |
| DFA compilation | 8 | 8 |
| Vocabulary regression testing | 4 | 4 |
| Exact semantic equivalence | 16 | 16 |
| Translation scoring | 7 | 7 |
| **Total** | **65** | **65** |

**Pass rate:** 100%

**Execution time:** 0.54 seconds

**Environment:** Windows, Python project virtual environment managed by uv.

## Reproducing the Results

From the repository root, execute:

```powershell
uv run --no-sync pytest tests/test_mctf_constraints.py -v
```

Observed summary:

```text
65 passed in 0.54s
```

## Example Verification Cases

| Constraint | Formula | Result |
|---|---|---|
| S-2 | `G(!collision)` | Reference |
| S-2 | `!F(collision)` | Semantically equivalent |
| S-2 | `F(!collision)` | Not equivalent |
| S-6 | `G(!capture \| carrying_opponent_flag)` | Semantically equivalent |
| S-8 | Flag loss without flag reset | Not equivalent |

## Implementation Scope

- Formalized all eight hard safety constraints.
- Defined a domain-specific atomic proposition vocabulary.
- Extended the existing LTLf compiler and semantic equivalence checker.
- Preserved the default proposition vocabulary through regression tests.
- Reused the existing CTF translation scoring infrastructure.
- No changes to reinforcement learning or simulator code.

## Limitations and Future Work

The results establish syntax validity, satisfiability, and formal semantic verification over abstract finite Boolean traces. They do not establish physical realizability, runtime safety enforcement, or live English-to-LTL translation accuracy.

Full repository regression verification and independent review of reference specifications remain pending.

Future work includes natural-language paraphrase benchmarking, translation reliability evaluation, game correctness constraints, and tactical objectives.