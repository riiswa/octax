"""OctaxEnv's step."""

import jax
import jax.numpy as jnp

from octax.environments import create_environment


def test_timers_stop_at_zero():
    env, _ = create_environment("airplane")
    state, _, _ = env.reset(jax.random.PRNGKey(0))
    # 0x200: jump to 0x200, so that the game leaves its timers alone.
    memory = state.memory.at[jnp.array([0x200, 0x201])].set(jnp.array([0x12, 0x00], jnp.uint8))
    two = jnp.full((), 2, jnp.uint8)
    state = state.replace(memory=memory, pc=jnp.full_like(state.pc, 0x200), delay_timer=two, sound_timer=two)
    delays, sounds = [], []
    for _ in range(4):
        state, *_ = env.step(state, 0)
        delays.append(int(state.delay_timer))
        sounds.append(int(state.sound_timer))
    assert delays == [1, 0, 0, 0]
    assert sounds == [1, 0, 0, 0]
    assert state.delay_timer.dtype == jnp.uint8
