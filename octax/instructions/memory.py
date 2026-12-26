"""CHIP-8 memory and register operations."""

import jax
import jax.numpy as jnp
from octax.state import EmulatorState
from octax.decode import DecodedInstruction


def execute_set(state: EmulatorState, instruction: DecodedInstruction) -> EmulatorState:
    """6XNN - Set VX = NN."""
    return state.replace(V=state.V.at[instruction.x].set(instruction.nn))


def execute_add(state: EmulatorState, instruction: DecodedInstruction) -> EmulatorState:
    """7XNN - Add NN to VX."""
    return state.replace(V=state.V.at[instruction.x].add(instruction.nn))


def execute_set_index(state: EmulatorState, instruction: DecodedInstruction) -> EmulatorState:
    """ANNN - Set I = NNN."""
    return state.replace(I=jnp.astype(instruction.nnn, jnp.uint16))


def execute_random(state: EmulatorState, instruction: DecodedInstruction) -> EmulatorState:
    """CXNN - Set VX = random & NN."""
    key, subkey = jax.random.split(state.rng)
    random_value = jax.random.randint(subkey, shape=(), minval=0, maxval=256, dtype=jnp.uint8)
    return state.replace(V=state.V.at[instruction.x].set(random_value & instruction.nn), rng=key)


def write_memory(state: EmulatorState, before: EmulatorState, instruction: DecodedInstruction) -> EmulatorState:
    """FX33 (VX's decimal digits at I) and FX55 (V0 to VX at I), from the state
    before the instruction. Writes at most 16 bytes; those past the end are dropped."""
    is_bcd = (instruction.raw & 0xF0FF) == 0xF033
    is_store = (instruction.raw & 0xF0FF) == 0xF055
    value = before.V[instruction.x]
    digits = jnp.zeros_like(before.V).at[:3].set(jnp.stack([value // 100, value // 10 % 10, value % 10]))
    count = jnp.where(is_bcd, 3, jnp.where(is_store, instruction.x + 1, 0))
    offsets = jnp.arange(16)
    addresses = jnp.where(offsets < count, before.I + offsets, state.memory.size)
    values = jnp.where(is_bcd, digits, before.V)
    return state.replace(memory=state.memory.at[addresses].set(values, mode="drop"))
