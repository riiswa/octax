"""Tests for create_environment."""

import pathlib

import jax
import pytest

import octax.environments
from octax.environments import create_environment

MODULES = sorted(
    p.stem for p in pathlib.Path(octax.environments.__file__).parent.glob("*.py") if p.stem != "__init__"
)
CAVERNS = ["cavern1", "cavern2", "cavern3", "cavern4a", "cavern4b", "cavern5", "cavern6"]


@pytest.mark.parametrize("env_id", MODULES + CAVERNS)
def test_environment_can_be_created(env_id):
    create_environment(env_id)


def test_a_level_does_not_change_the_default_rom():
    default = create_environment("cavern")[0].rom_path
    create_environment("cavern3")
    assert create_environment("cavern")[0].rom_path == default


@pytest.mark.parametrize("game, register, value", [("filter", 14, 99), ("missile", 5, 0)])
def test_a_won_game_ends(game, register, value):
    env, _ = create_environment(game)
    state, _, _ = env.reset(jax.random.PRNGKey(0))
    state, _, _, terminated, _, _ = env.step(state, 0)
    assert not terminated
    state = state.replace(V=state.V.at[register].set(value))
    assert env.step(state, 0)[3]
