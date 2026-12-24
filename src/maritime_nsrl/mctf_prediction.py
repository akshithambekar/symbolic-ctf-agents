"""Atomic proposition vocabulary for MCTF safety specifications."""
PREDICATE_DEFINITIONS = {
    "in_bounds": (
        "Every agent remains within the playing field."
    ),

    "collision": (
        "At least one distinct pair of agents is at or within "
        "the specified collision radius."
    ),

    "valid_action": (
        "The agent commands a speed of 0 or 2 m/s and a "
        "heading within the permitted range."
    ),

    "at_most_one_flag": (
        "The agent possesses no more than one flag."
    ),

    "unique_flag_carrier": (
        "The specified flag has no more than one carrier."
    ),

    "capture": (
        "The specified agent performs a capture event."
    ),

    "carrying_opponent_flag": (
        "The specified agent possesses the opponent flag."
    ),

    "tag_penalty": (
        "A tag penalty is applied to the specified agent."
    ),

    "in_opponent_half": (
        "The specified agent is located in the opponent half."
    ),

    "tagged": (
        "The specified agent experiences a tagging event."
    ),

    "opponent_flag_at_base": (
        "The opponent flag is located at its original base."
    ),
}
SAFETY_AP = frozenset(PREDICATE_DEFINITIONS)

