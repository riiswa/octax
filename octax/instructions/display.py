"""CHIP-8 display operations."""

import jax.numpy as jnp
from octax.state import EmulatorState
from octax.decode import DecodedInstruction
from octax.constants import SCREEN_WIDTH, SCREEN_HEIGHT

SPRITE_ROWS, SPRITE_COLUMNS = 15, 8


def draw_sprite(display, memory, address, vx, vy, n):
    """DXYN's drawing: XOR the N-row sprite stored at ``address`` onto the
    screen at (VX, VY), clipped at the screen's edges, touching only the
    sprite's 8 columns. Returns the new screen and whether a lit pixel was
    turned off (VF)."""
    rows, columns = jnp.arange(SPRITE_ROWS), jnp.arange(SPRITE_COLUMNS)
    sprite = jnp.where(rows < n, memory[address + rows], 0).astype(jnp.uint32)
    # Each column's pixels as a screen word, bit r for row r, then moved down to
    # VY: the rows past the bottom edge are shifted out.
    pixels = (sprite >> (7 - columns)[:, None]) & 1
    words = jnp.sum(pixels << rows, axis=1, dtype=jnp.uint32) << (vy % SCREEN_HEIGHT)
    x = vx % SCREEN_WIDTH + columns
    under = display.at[x].get(mode="fill", fill_value=0)
    return display.at[x].set(under ^ words, mode="drop"), jnp.any(under & words)


def write_screen(state: EmulatorState, before: EmulatorState, instruction: DecodedInstruction) -> EmulatorState:
    """00E0 (clear the screen) and DXYN (draw a sprite of height N at (VX, VY))."""
    is_draw = instruction.opcode == 0xD
    display = jnp.where(instruction.raw == 0x00E0, jnp.zeros_like(state.display), state.display)
    # state.memory, not before.memory: equal on a DXYN, and reading the older
    # buffer after write_memory's in-place write would make XLA copy it.
    display, collision = draw_sprite(
        display, state.memory, before.I, before.V[instruction.x], before.V[instruction.y],
        jnp.where(is_draw, instruction.n, 0),  # no rows: nothing drawn
    )
    return state.replace(display=display, V=jnp.where(is_draw, state.V.at[15].set(collision), state.V))
