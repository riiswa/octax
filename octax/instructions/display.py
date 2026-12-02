"""CHIP-8 display operations."""

import jax.numpy as jnp
from octax.state import EmulatorState
from octax.decode import DecodedInstruction
from octax.constants import SCREEN_WIDTH, SCREEN_HEIGHT

SPRITE_ROWS, SPRITE_COLUMNS = 15, 8


def draw_sprite(display, memory, address, vx, vy, n, enabled=True):
    """DXYN's drawing: XOR the N-row sprite stored at ``address`` onto the
    screen at (VX, VY), clipped at the screen's edges, touching only the
    sprite's 8 columns. Returns the new screen and whether a lit pixel was
    turned off (VF). Nothing changes where ``enabled`` is false."""
    rows = jnp.arange(SPRITE_ROWS)
    columns = jnp.arange(SPRITE_COLUMNS)
    x = vx % SCREEN_WIDTH + columns
    y = vy % SCREEN_HEIGHT + rows
    # lit[c, r]: the sprite's pixel in column c and row r, kept on the screen.
    lit = (memory[address + rows][None, :] >> (7 - columns)[:, None]) & 1
    lit = lit & (rows < n) & (y < SCREEN_HEIGHT) & enabled
    # Each column's pixels as the bits of its screen word; a row cut at the
    # bottom edge is 0 in lit, so its clamped shift adds nothing.
    shifts = jnp.minimum(y, SCREEN_HEIGHT - 1).astype(jnp.uint32)
    words = jnp.sum(lit.astype(jnp.uint32) << shifts, axis=1, dtype=jnp.uint32)
    under = display.at[x].get(mode="fill", fill_value=0)
    return display.at[x].set(under ^ words, mode="drop"), jnp.any((under & words) != 0)


def execute_display(state: EmulatorState, instruction: DecodedInstruction) -> EmulatorState:
    """DXYN - Draw sprite at (VX, VY) with height N."""
    display, collision = draw_sprite(
        state.display, state.memory, state.I, state.V[instruction.x], state.V[instruction.y], instruction.n
    )
    return state.replace(display=display, V=state.V.at[15].set(collision))
