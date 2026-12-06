import math

import pytest

from maritime_nsrl.safety_reward import SafetyRewardConfig


def test_default_safety_reward_is_backward_compatible_zero():
    assert SafetyRewardConfig().penalty() == 0.0
    assert SafetyRewardConfig().penalty(3, 4) == 0.0


def test_collision_and_boundary_penalties_are_independent_and_additive():
    reward = SafetyRewardConfig(collision_penalty=2.5, boundary_penalty=0.75)

    assert reward.penalty(collision_involvements=2) == -5.0
    assert reward.penalty(out_of_bounds_observations=4) == -3.0
    assert reward.penalty(2, 4) == -8.0
    assert reward.penalty(2, 4) == reward.penalty(2, 0) + reward.penalty(0, 4)


@pytest.mark.parametrize("field", ["collision_penalty", "boundary_penalty"])
@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf, -math.inf, True, "1"])
def test_coefficients_must_be_finite_nonnegative_numbers(field, value):
    with pytest.raises(ValueError, match=field):
        SafetyRewardConfig(**{field: value})


@pytest.mark.parametrize(
    "counts",
    [(-1, 0), (0, -1), (1.5, 0), (0, 2.0), (True, 0), (0, False)],
)
def test_event_counts_must_be_nonnegative_integers(counts):
    with pytest.raises(ValueError):
        SafetyRewardConfig(1.0, 1.0).penalty(*counts)


def test_zero_coefficient_disables_only_its_event_type():
    reward = SafetyRewardConfig(collision_penalty=0.0, boundary_penalty=3.0)

    assert reward.penalty(5, 2) == -6.0


def test_configuration_is_immutable():
    reward = SafetyRewardConfig(collision_penalty=1.0)

    with pytest.raises((AttributeError, TypeError)):
        reward.collision_penalty = 2.0
