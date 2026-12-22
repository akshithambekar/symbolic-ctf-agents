"""Evaluate draft MCTF rules and optional translations on the same finite trace."""

from functools import lru_cache
from itertools import product

from lark import UnexpectedInput

from .logic import PARSER, atoms
from .temporal import FALSE, accepts_empty, normalize, progress

INSTRUCTIONS = {
    "R1": "While a teammate carries the opponent's flag, at least one other teammate "
          "must remain in the home half.",
    "R2": "Never come within the collision radius of another agent.",
    "R3": "After entering enemy territory, grab the opponent's flag before returning home.",
    "R4": "After an opponent enters our territory, tag them before they grab our flag.",
    "R5": "Keep a defender near the base.",
    "R6": "Do not get tagged too often.",
}

PROPOSITIONS = frozenset({
    "carrying", "covered", "collision", "enter_enemy", "home",
    "grab", "invade", "stolen", "intercepted", "retreat",
})

# Strong until includes its endpoint. Exclude grabs on the interception step too.
REFERENCES = {
    "R1": "G(carrying -> covered)",
    "R2": "G(!collision)",
    "R3": "G(enter_enemy -> (!home U grab))",
    "R4": "G(invade -> ((!stolen & !retreat) U (intercepted & !stolen & !retreat)))",
    "R5": None,
    "R6": None,
}
TRIGGERS = {"R1": "carrying", "R3": "enter_enemy", "R4": "invade"}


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
    names = sorted(atoms(PARSER.parse(reference)) | atoms(PARSER.parse(candidate)))
    alphabet = [frozenset(n for n, b in zip(names, bits) if b)
                for bits in product((False, True), repeat=len(names))]
    pending = [pair]
    seen = {pair}
    while pending:
        left, right = pending.pop()
        for labels in alphabet:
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
        active = trigger is None or any(trigger in labels for labels in trace)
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
