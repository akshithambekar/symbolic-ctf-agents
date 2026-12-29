"""Evaluate draft MCTF rules and optional translations on the same finite trace."""

from functools import lru_cache
from itertools import product

from lark import UnexpectedInput

from .logic import PARSER, atoms
from .temporal import FALSE, accepts_empty, normalize, progress

INSTRUCTIONS = {
    "R1": "Blue agent 0 must never leave the playing field.",
    "R2": "Never come within the collision radius of another agent.",
    "R3": "Blue agent 0 must grab the opponent's flag and then return to the home half.",
    "R4": "Whenever a carrier is tagged, they must lose possession and the carried flag "
          "must return to base in that simulator step.",
    "R5": "Keep a defender near the base.",
    "R6": "Do not get tagged too often.",
}

PROPOSITIONS = frozenset({
    "in_field", "collision", "home", "grab",
    "carrier_tagged_blue", "flag_lost_blue", "flag_at_base_blue",
    "carrier_tagged_red", "flag_lost_red", "flag_at_base_red",
})

REFERENCES = {
    "R1": "G(in_field)",
    "R2": "G(!collision)",
    "R3": "F(grab & X(F(home)))",
    "R4": "G((carrier_tagged_blue -> (flag_lost_blue & flag_at_base_blue)) & "
          "(carrier_tagged_red -> (flag_lost_red & flag_at_base_red)))",
    "R5": None,
    "R6": None,
}
TRIGGERS = {"R4": ("carrier_tagged_blue", "carrier_tagged_red")}


def _verdict(formula, trace):
    if formula is None:
        return "reject", None
    if not isinstance(formula, str) or not 1 <= len(formula) <= 2000:
        raise ValueError("Expected a formula of 1 to 2000 characters or null")
    try:
        tree = PARSER.parse(formula)
        unknown = atoms(tree) - PROPOSITIONS
        if unknown:
            raise ValueError(f"Unknown propositions: {sorted(unknown)}")
        state = normalize(tree)
        for step, labels in enumerate(trace):
            state = progress(state, labels)
            if state == FALSE:
                return "fail", step
        if accepts_empty(state):
            return "pass", None
        return "fail", len(trace) - 1
    except (UnexpectedInput, RecursionError) as exc:
        raise ValueError("Invalid or excessively nested formula") from exc


@lru_cache(maxsize=128)
def equivalent(reference, candidate):
    """Compare all nonempty finite words over the joint Boolean vocabulary."""
    pair = tuple(normalize(PARSER.parse(f)) for f in (reference, candidate))
    if pair[0] == pair[1]:
        return True
    names = sorted(atoms(PARSER.parse(reference)) | atoms(PARSER.parse(candidate)))
    alphabet = [frozenset(n for n, b in zip(names, bits) if b)
                for bits in product((False, True), repeat=len(names))]
    pending = [pair]
    seen = {pair}
    transitions = 0
    while pending:
        left, right = pending.pop()
        for labels in alphabet:
            transitions += 1
            if transitions > 20000:
                return None
            a, b = progress(left, labels), progress(right, labels)
            if accepts_empty(a) != accepts_empty(b):
                return False
            if a != b and (a, b) not in seen:
                if len(seen) >= 256:
                    return None
                seen.add((a, b))
                pending.append((a, b))
    return True


def evaluate(rows, candidates=None):
    """Return one CSV row per rule. Omitted candidates are untested, null means reject."""
    if candidates is None:
        candidates = {}
    if not isinstance(candidates, dict) or candidates.keys() - REFERENCES.keys():
        raise ValueError("Candidates must map rule IDs R1 through R6 to formulas or null")

    trace = []
    for step, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("step") != step:
            raise ValueError(f"Expected trace step {step}")
        labels = row.get("props")
        if not isinstance(labels, list) or not all(
            isinstance(p, str) and p in PROPOSITIONS for p in labels
        ):
            raise ValueError(f"Invalid propositions at step {step}")
        trace.append(frozenset(labels))
    if not trace:
        raise ValueError("Cannot evaluate an empty trace")

    results = []
    for rule, formula in REFERENCES.items():
        trigger = TRIGGERS.get(rule)
        active = trigger is None or any(t in labels for labels in trace for t in trigger)
        reference, reference_failure = _verdict(formula, trace)
        candidate, candidate_failure = "missing", None
        diagnostic = ""
        if rule in candidates:
            try:
                candidate, candidate_failure = _verdict(candidates[rule], trace)
                if reference == "reject" and candidate != "reject":
                    candidate, candidate_failure = "translated", None
            except ValueError as exc:
                candidate, diagnostic = "invalid", str(exc)

        agreement = None
        if candidate not in {"missing", "invalid"}:
            agreement = reference == candidate
            if not agreement:
                if reference == "reject":
                    diagnostic = "Expected no matching rule"
                elif candidate == "reject":
                    diagnostic = "Rejected a supported rule"
                elif reference == "pass":
                    diagnostic = "Candidate rejects a trace the reference accepts"
                else:
                    diagnostic = "Candidate accepts a trace the reference rejects"

        equivalence = None
        if formula and candidate in {"pass", "fail"}:
            equivalence = equivalent(formula, candidates[rule])
        results.append({
            "equivalent": equivalence,
            "rule": rule,
            "reference": reference,
            "candidate": candidate,
            "active": active,
            "agreement": agreement,
            "reference_failure_step": reference_failure,
            "candidate_failure_step": candidate_failure,
            "diagnostic": diagnostic,
            "reference_formula": formula,
            "candidate_formula": candidates.get(rule),
        })
    return results
