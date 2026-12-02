"""CHIP-8 emulator state structures."""

import jax
import jax.numpy as jnp
from flax.struct import dataclass, PyTreeNode, field

from octax.constants import PROGRAM_START, FONT_START, FONT_DATA, SCREEN_WIDTH, SCREEN_HEIGHT, STACK_SIZE


@dataclass(frozen=True)
class StackState:
    """Stack state for subroutine calls."""
    data: jnp.ndarray = field(default_factory=lambda: jnp.zeros(STACK_SIZE, dtype=jnp.uint16))
    pointer: int = 0


class EmulatorState(PyTreeNode):
    """Main CHIP-8 emulator state."""
    rng: jax.random.PRNGKey
    memory: jnp.ndarray = field(default_factory=lambda: jnp.zeros(4096, dtype=jnp.uint8))
    pc: jnp.ndarray = field(default_factory=lambda: jnp.astype(PROGRAM_START, jnp.uint16))
    # The screen, one bit a pixel: bit y of word x is the pixel at (x, y).
    # unpack_display gives it as (64, 32) booleans.
    display: jnp.ndarray = field(default_factory=lambda: jnp.zeros(SCREEN_WIDTH, dtype=jnp.uint32))
    stack: StackState = field(default_factory=StackState)
    delay_timer: jnp.ndarray = field(default_factory=lambda: jnp.zeros((), dtype=jnp.uint8))
    sound_timer: jnp.ndarray = field(default_factory=lambda: jnp.zeros((), dtype=jnp.uint8))
    keypad: jnp.ndarray = field(default_factory=lambda: jnp.zeros(16, dtype=jnp.bool_))
    V: jnp.ndarray = field(default_factory=lambda: jnp.zeros(16, dtype=jnp.uint8))
    I: jnp.ndarray = field(default_factory=lambda: jnp.zeros((), dtype=jnp.uint16))
    modern_mode: bool = field(pytree_node=False, default=True)


def unpack_display(display: jnp.ndarray) -> jnp.ndarray:
    """A screen's (..., 64) words as (..., 64, 32) booleans, indexed [x, y]."""
    bits = jnp.arange(SCREEN_HEIGHT, dtype=jnp.uint32)
    return ((display[..., None] >> bits) & 1).astype(jnp.bool_)


def pack_display(pixels: jnp.ndarray) -> jnp.ndarray:
    """(..., 64, 32) booleans, indexed [x, y], as a screen's (..., 64) words."""
    bits = jnp.arange(SCREEN_HEIGHT, dtype=jnp.uint32)
    return jnp.sum(pixels.astype(jnp.uint32) << bits, axis=-1, dtype=jnp.uint32)


def create_state(rng: jax.random.PRNGKey = jax.random.PRNGKey(0)) -> EmulatorState:
    """Create initial emulator state with font data loaded."""
    state = EmulatorState(rng)
    return state.replace(memory=state.memory.at[FONT_START:FONT_START + len(FONT_DATA)].set(FONT_DATA))
