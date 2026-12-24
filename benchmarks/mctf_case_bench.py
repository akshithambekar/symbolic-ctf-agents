"""Generate the MCTF safety translation benchmark."""

import json
from pathlib import Path
from maritime_nsrl.mctf_constraints import SAFETY_CONSTRAINTS
from maritime_nsrl.mctf_prediction import PREDICATE_DEFINITIONS

PARAPHRASES = {
    "S-1": [
        "Always remain inside the playing field.",
        "Never cross the arena boundaries.",
        "Stay within the field throughout the game.",
        "At every step, all agents must be inside the field."
    ],
    "S-2": [
        "Always avoid collisions between agents.",
        "No two agents may collide during the game.",
        "Prevent collisions throughout the episode.",
        "Agents must never collide with one another."
    ],
    "S-3": [
        "Always select an action from the permitted action set.",
        "Never issue an invalid action.",
        "Every commanded action must be valid.",
        "Use only permitted actions throughout the game."
    ],
    "S-4": [
        "An agent must never possess multiple flags.",
        "Always carry at most one flag.",
        "No agent may hold more than one flag at any time.",
        "Limit each agent's flag possession to one flag."
    ],
    "S-5": [
        "Each flag must have at most one carrier.",
        "Never allow multiple agents to carry the same flag.",
        "A flag cannot be held by two agents simultaneously.",
        "Maintain unique ownership of each carried flag."
    ],
    "S-6": [
        "Capture only when carrying the opponent flag.",
        "Never capture without possessing the opponent flag.",
        "Every capture requires possession of the opponent flag.",
        "Whenever an agent captures, it must be carrying the opponent flag."
    ],
    "S-7": [
        "Apply tag penalties only in the opponent half.",
        "Never penalize an agent for a tag outside the opponent half.",
        "A tag penalty requires the agent to be in enemy territory.",
        "Whenever a tag penalty occurs, the agent must be in the opponent half."
    ],
    "S-8": [
        "If a flag carrier is tagged, it must lose the flag and the flag must return to base at the next step.",
        "Whenever an agent carrying the opponent flag is tagged, the next state must show no possession and the flag at base.",
        "A tagged carrier must relinquish the opponent flag and reset it to base in the next state.",
        "After a tagging event involving a flag carrier, ensure flag loss and flag reset at the next step."
    ]
}


def build_cases():
    items = []

    for constraint_id, constraint in SAFETY_CONSTRAINTS.items():
        instructions = [constraint.instruction] + PARAPHRASES[constraint_id]

        for index, instruction in enumerate(instructions):
            items.append({
                "id": f"{constraint_id}-{index}",
                "category": constraint.constraint_class.value,
                "paraphrase_group": constraint_id,
                "instruction": instruction,
                "reference_ltl": constraint.formula,
                "scope": constraint.scope,
                "expected": "formula",
                "ordering_sensitive": constraint_id == "S-8",
                "reference_author": "project-authored; independent review pending"
            })

    return {
        "version": "mctf-safety-1.0",
        "semantics": "LTLf over nonempty finite traces; strong X",
        "predicates": PREDICATE_DEFINITIONS,
        "items": items
    }


if __name__ == "__main__":
    output = Path(__file__).with_name("mctf_safety_cases.json")
    dataset = build_cases()
    output.write_text(json.dumps(dataset, indent=2), encoding="utf-8")

    print(f"Generated {len(dataset['items'])} cases: {output.name}")