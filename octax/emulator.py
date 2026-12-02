"""Main CHIP-8 emulator execution engine."""

import jax
import jax.lax
import jax.numpy as jnp
from octax.state import EmulatorState
from octax.decode import decode
from octax.constants import PROGRAM_START
from octax.instructions.system import execute_system_instruction, no_op
from octax.instructions.control_flow import (
    execute_jump, execute_call, execute_skip_if_equal_immediate,
    execute_skip_if_not_equal_immediate, execute_skip_if_equal_register,
    execute_skip_if_not_equal_register, execute_jump_with_offset_modern,
    execute_jump_with_offset_legacy, execute_skip_if_key
)
from octax.instructions.alu import execute_alu_operation
from octax.instructions.memory import execute_set, execute_add, execute_set_index, execute_random
from octax.instructions.misc import execute_misc_instruction
from octax.instructions.display import draw_sprite


MEMORY_SIZE = 4096


def _keep_memory_and_screen(branch):
    """The branch's changes but to memory and the screen, which execute()
    writes once, on the bytes and pixels an instruction touches. Batched over
    environments, the switch runs every branch for every environment, so a
    branch returning a new 4 KB memory or 2 KB screen would move them for
    every environment at every instruction."""
    def run(state: EmulatorState, instruction) -> EmulatorState:
        return branch(state, instruction).replace(memory=state.memory, display=state.display)
    return run


def _write_memory(state: EmulatorState, before: EmulatorState, instruction) -> EmulatorState:
    """FX33 (VX's decimal digits at I) and FX55 (V0 to VX at I), from the
    registers before the instruction; up to 16 bytes, the others dropped."""
    lanes = jnp.arange(16)
    is_bcd = (instruction.opcode == 0xF) & (instruction.nn == 0x33)
    is_store = (instruction.opcode == 0xF) & (instruction.nn == 0x55)
    value = before.V[instruction.x]
    digits = jnp.zeros(16, jnp.uint8).at[:3].set(
        jnp.stack([value // 100, (value // 10) % 10, value % 10]).astype(jnp.uint8))
    count = jnp.where(is_bcd, 3, jnp.where(is_store, instruction.x + 1, 0))
    addresses = jnp.where(lanes < count, before.I + lanes, MEMORY_SIZE)
    values = jnp.where(is_bcd, digits, before.V)
    return state.replace(memory=state.memory.at[addresses].set(values, mode="drop"))


def _write_screen(state: EmulatorState, before: EmulatorState, instruction) -> EmulatorState:
    """00E0 (clear) and DXYN (draw a sprite), on the sprite's pixels only."""
    is_draw = instruction.opcode == 0xD
    display = jnp.where(instruction.raw == 0x00E0, jnp.zeros_like(state.display), state.display)
    # Memory after _write_memory, which leaves it as it was on a DXYN: reading
    # the earlier buffer after that in-place write would make XLA copy it.
    display, collision = draw_sprite(
        display, state.memory, before.I, before.V[instruction.x], before.V[instruction.y],
        instruction.n, enabled=is_draw,
    )
    return state.replace(display=display, V=jnp.where(is_draw, state.V.at[15].set(collision), state.V))


def execute(state: EmulatorState, instruction: int) -> EmulatorState:
    """Execute single CHIP-8 instruction."""
    decoded_instruction = decode(instruction)

    after = jax.lax.switch(
        decoded_instruction.opcode,
        [
            _keep_memory_and_screen(execute_system_instruction),
            execute_jump,
            execute_call,
            execute_skip_if_equal_immediate,
            execute_skip_if_not_equal_immediate,
            execute_skip_if_equal_register,
            execute_set,
            execute_add,
            execute_alu_operation,
            execute_skip_if_not_equal_register,
            execute_set_index,
            execute_jump_with_offset_modern if state.modern_mode else execute_jump_with_offset_legacy,
            execute_random,
            no_op,  # DXYN: _write_screen
            execute_skip_if_key,
            _keep_memory_and_screen(execute_misc_instruction),
        ],
        state, decoded_instruction
    )
    after = _write_memory(after, state, decoded_instruction)
    return _write_screen(after, state, decoded_instruction)

def _pack_u16(high: jnp.uint8, low: jnp.uint8) -> jnp.uint16:
    """Pack two bytes into uint16."""
    return (high.astype(jnp.uint16) << 8) | low.astype(jnp.uint16)


def _unpack_u16(value: jnp.uint16) -> tuple[jnp.uint8, jnp.uint8]:
    """Unpack uint16 into two bytes."""
    return (value >> 8).astype(jnp.uint8), (value & 0xFF).astype(jnp.uint8)


def fetch(state: EmulatorState) -> tuple[EmulatorState, jnp.uint16]:
    """Fetch next instruction from memory."""
    instruction = _pack_u16(state.memory[state.pc], state.memory[state.pc + 1])
    return state.replace(pc=state.pc + 2), instruction


def load_rom(state: EmulatorState, filename: str) -> EmulatorState:
    """Load ROM data into CHIP-8 memory starting at 0x200."""
    with open(filename, 'rb') as f:
        rom_data = f.read()
    rom_array = jnp.array(list(rom_data), dtype=jnp.uint8)
    new_memory = state.memory.at[PROGRAM_START:PROGRAM_START + len(rom_data)].set(rom_array)
    return state.replace(memory=new_memory)