"""Games play the same after a change to the emulator's internals.

Characterization test: tests/data/same_game_<game>.npz pins how octax played
at commit 1f87b1f (riiswa/octax#21), with timers that stop at 0, not a CHIP-8
specification, so it may hold that commit's bugs. A change meant to alter how games play re-records
it: ``python tests/test_same_game.py``.
"""

import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from octax import unpack_display
from octax.environments import create_environment

DATA = pathlib.Path(__file__).parent / "data"
# Between them they clear the screen (airplane, 00E0), store registers
# (blinky, FX55), write decimal digits (brix, FX33), and draw sprites across
# the screen's edges (all three).
GAMES = ("airplane", "blinky", "brix")
ENVS, STEPS = 8, 200


def play(name: str) -> dict:
    """ENVS games of STEPS random actions, from fixed keys, each starting
    again when it ends: a checksum of every observation, the rewards and
    episode ends, and the final states."""
    game = create_environment(name)[0]
    weights = jnp.asarray(np.random.RandomState(0).randint(1, 1 << 16, size=(game.frame_skip, 64, 32)), jnp.int32)

    def step(state, key):
        action_key, reset_key = jax.random.split(key)
        actions = jax.random.randint(action_key, (ENVS,), 0, game.num_actions)
        state, obs, reward, terminated, truncated, _ = jax.vmap(game.step)(state, actions)
        done = terminated | truncated
        new_games = jax.vmap(game.reset)(jax.random.split(reset_key, ENVS))[0]
        state = jax.tree.map(
            lambda new, old: jnp.where(done.reshape((-1,) + (1,) * (old.ndim - 1)), new, old), new_games, state)
        return state, (jnp.sum(obs.astype(jnp.int32) * weights, axis=(1, 2, 3)), reward, done)

    state = jax.vmap(game.reset)(jax.random.split(jax.random.PRNGKey(0), ENVS))[0]
    keys = jax.random.split(jax.random.PRNGKey(1), STEPS)
    state, (frames, rewards, dones) = jax.jit(lambda s, k: jax.lax.scan(step, s, k))(state, keys)
    return {
        "frames": frames, "rewards": rewards, "dones": dones,
        "memory": state.memory, "screen": unpack_display(state.display), "V": state.V, "I": state.I, "pc": state.pc,
        "stack": state.stack.data, "stack_pointer": state.stack.pointer,
        "delay_timer": state.delay_timer, "sound_timer": state.sound_timer,
    }


@pytest.mark.parametrize("name", GAMES)
def test_game_plays_as_recorded(name):
    recorded = np.load(DATA / f"same_game_{name}.npz")
    played = play(name)
    assert sorted(played) == sorted(recorded.files)
    for key, value in played.items():
        np.testing.assert_array_equal(np.asarray(value), recorded[key], err_msg=f"{name}: {key}")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name in GAMES:
        np.savez_compressed(DATA / f"same_game_{name}.npz", **{k: np.asarray(v) for k, v in play(name).items()})
