"""
Hard Safety Constraints From MCTF_LTL_games_specifications_rules PDF Implementation.
S-1 (Never leave the playing field) coming from translation.py
S-2 (Never collide with another agent) coming from trace_monitor.py
"""
from dataclasses import dataclass
from enum import Enum


class SafetyConstraintClass(str, Enum):
    Solid_Safety_Constraint = "solid_safety_constraint"
    GAME_CORRECTNESS = "game_correctness"
    TACTICAL_OBJECTIVE = "tactical_objective"


@dataclass(frozen=True)
class Constraint:
    id: str
    instruction: str
    constraint_class: SafetyConstraintClass
    formula: str
    scope: str


SAFETY_CONSTRAINTS = {
    "S-1": Constraint(
        id="S-1",
        instruction="Never leave the playing field.",
        constraint_class=SafetyConstraintClass.Solid_Safety_Constraint,
        formula="G(in_bounds)",
        scope="all_agents",
    ),
    "S-2": Constraint(
        id="S-2",
        instruction="Never collide with another agent.",
        constraint_class=SafetyConstraintClass.Solid_Safety_Constraint,
        formula="G(!collision)",
        scope="all_agent_pairs",
    ),
    "S-3": Constraint(
        id="S-3",
        instruction="Do not issue an action outside the permitted action set.",
        constraint_class=SafetyConstraintClass.Solid_Safety_Constraint,
        formula="G(valid_action)",
        scope="per_agent",
    ),
    "S-4": Constraint(
        id="S-4",
        instruction="Do not carry more than one flag.",
        constraint_class=SafetyConstraintClass.Solid_Safety_Constraint,
        formula="G(at_most_one_flag)",
        scope="per_agent",
    ),
    "S-5": Constraint(
        id="S-5",
        instruction="A flag may have at most one carrier.",
        constraint_class=SafetyConstraintClass.Solid_Safety_Constraint,
        formula="G(unique_flag_carrier)",
        scope="per_flag",
    ),
    "S-6": Constraint(
        id="S-6",
        instruction="A capture may occur only while carrying the opponent flag.",
        constraint_class=SafetyConstraintClass.Solid_Safety_Constraint,
        formula="G(capture -> carrying_opponent_flag)",
        scope="per_agent",
    ),
    "S-7": Constraint(
        id="S-7",
        instruction="A tag penalty applies only to an agent in the opponent half.",
        constraint_class=SafetyConstraintClass.Solid_Safety_Constraint,
        formula="G(tag_penalty -> in_opponent_half)",
        scope="per_agent",
    ),
    "S-8": Constraint(
        id="S-8",
        instruction="A tagged flag carrier must lose possession and reset the opponent flag.",
        constraint_class=SafetyConstraintClass.Solid_Safety_Constraint,
        formula = "G((tagged & carrying_opponent_flag) -> X(!carrying_opponent_flag & opponent_flag_at_base))",
        scope="per_agent",
    ),
}
