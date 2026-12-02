"""CHIP-8 display operations."""

import jax.numpy as jnp
from octax.state import EmulatorState
from octax.decode import DecodedInstruction
from octax.constants import SCREEN_WIDTH, SCREEN_HEIGHT

SPRITE_ROWS, SPRITE_COLUMNS = 15, 8


def draw_sprite(display, memory, address, vx, vy, n, enabled=True):
    """DXYN's drawing: XOR the N-row sprite stored at ``address`` onto the
    screen at (VX, VY), clipped at the screen's edges, touching only the
    sprite's 8 x 15 pixels. Returns the new screen and whether a lit pixel
    was turned off (VF). Nothing changes where ``enabled`` is false."""
    rows = jnp.arange(SPRITE_ROWS)[:, None]
    columns = jnp.arange(SPRITE_COLUMNS)[None, :]
    x = vx % SCREEN_WIDTH + columns
    y = vy % SCREEN_HEIGHT + rows
    sprite = ((memory[address + rows] >> (7 - columns)) & 1).astype(jnp.bool_)
    sprite = sprite & (rows < n) & (x < SCREEN_WIDTH) & (y < SCREEN_HEIGHT) & enabled
    under = display.at[x, y].get(mode="fill", fill_value=False)
    return display.at[x, y].set(under ^ sprite, mode="drop"), jnp.any(under & sprite)


def execute_display(state: EmulatorState, instruction: DecodedInstruction) -> EmulatorState:
    """DXYN - Draw sprite at (VX, VY) with height N."""
    display, collision = draw_sprite(
        state.display, state.memory, state.I, state.V[instruction.x], state.V[instruction.y], instruction.n
    )
    return state.replace(display=display, V=state.V.at[15].set(collision))
