"""Tests for execute() as a whole."""

import jax
import pytest

from octax import create_state, execute


@pytest.mark.parametrize("instruction", [0x6005, 0x00E0, 0xD015, 0xF033])
def test_execute_outside_jit_compiles_once(instruction):
    """play.py calls execute() outside jax.jit for every instruction: a second
    call must reuse what the first one compiled."""
    state = create_state()
    execute(state, instruction)
    compiled = []

    def listen(event, duration, **kwargs):
        if "backend_compile" in event:
            compiled.append(event)

    jax.monitoring.register_event_duration_secs_listener(listen)
    try:
        execute(state, instruction)
        assert not compiled
    finally:
        jax.monitoring.clear_event_listeners()
