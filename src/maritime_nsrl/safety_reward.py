"""Strategy-independent accounting for physical safety penalties.

This module only converts observed physical events into an additive reward
term. It does not inspect mission logic, choose actions, or mutate simulator
state.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real


def _nonnegative_finite_coefficient(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return result


def _event_count(name: str, value: Integral) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a nonnegative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return result


@dataclass(frozen=True)
class SafetyRewardConfig:
    """Weights for physical collisions and controlled-unit boundary events.

    Coefficients are nonnegative magnitudes. ``penalty`` returns the signed
    reward contribution, so the result is always nonpositive. Zero defaults
    leave existing reward definitions unchanged.
    """

    collision_penalty: float = 0.0
    boundary_penalty: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "collision_penalty",
            _nonnegative_finite_coefficient("collision_penalty", self.collision_penalty),
        )
        object.__setattr__(
            self,
            "boundary_penalty",
            _nonnegative_finite_coefficient("boundary_penalty", self.boundary_penalty),
        )

    def penalty(
        self,
        collision_involvements: int = 0,
        out_of_bounds_observations: int = 0,
    ) -> float:
        """Return the exact additive penalty for the supplied event counts.

        ``collision_involvements`` counts newly recorded collision
        involvements for controlled units. ``out_of_bounds_observations``
        counts controlled-unit out-of-bounds flags across committed simulator
        observations. Neither count is deduplicated or inferred here.
        """
        collisions = _event_count("collision_involvements", collision_involvements)
        boundary_events = _event_count(
            "out_of_bounds_observations", out_of_bounds_observations
        )
        return -(
            self.collision_penalty * collisions
            + self.boundary_penalty * boundary_events
        )
