# Changelog

All notable changes to Octax are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and the project adheres to [Semantic Versioning](https://semver.org/).

---

## [0.2.0] — Unreleased

### Breaking
- `EmulatorState.display` holds the screen one bit a pixel, as 64 `uint32` words (bit y of word x
  is the pixel at (x, y)), instead of `(64, 32)` booleans. `unpack_display(state.display)` gives
  the old array. Observations, `OctaxEnv.render` and `create_video` are unchanged.
- The PPO and PQN agents' network changed (see Fixed): saved parameters from 0.1.1 do not load,
  and training results differ.
- The training extra needs gymnax 1.1. `OctaxGymnaxWrapper.step` returns
  `(obs, state, reward, terminated, truncated, info)`; use the new `OctaxRejaxWrapper` with rejax
  and the PPO and PQN agents.

### Added
- `pack_display` and `unpack_display`.
- `OctaxRejaxWrapper`, for algorithms that expect a single `done`.
- `train.py staggered_resets=true` (`octax.agents.init_staggered`): the environments do not all reset
  together in games that last until the time limit. Off by default.

### Changed
- The emulator writes memory and the screen once per instruction, only where the instruction
  touches them. Games play the same (`tests/test_same_game.py`). With 25,600 brix environments on
  an NVIDIA L40S, the emulator alone steps 7.9 million times a second, against 331 thousand in 0.1.1.
- With several seeds under `jax.vmap`, as in `train.py`, the PPO and PQN agents learn one seed at a
  time: vmapped convolutions have slow gradients on GPU. `train.py` with 12 seeds on brix (1.3 million
  steps, NVIDIA L40S) takes 126 s instead of 231 s with PPO, and 131 s instead of 233 s with PQN.
- With the gymnax wrappers, episodes stop after 4,500 steps, not 4,501, and a longer
  `max_steps_in_episode` is honoured.
- `play.py` compiles the emulator, and runs several times faster.
- New training curves in the README.

### Fixed
- The agents' convolutions slide over the screen's rows and columns, with the stacked frames as
  channels. They used to read the 64 columns as channels, and the second and third were
  one-dimensional.
  The network keeps about the same number of parameters (337 thousand for PPO).
- The delay and sound timers stop at 0. They started again from 255, which changes `blinky` (the
  ghosts were almost always harmless), `missile`, `tetris` and `rocket`: their scores do not compare
  with 0.1.1's.
- `filter` ends at 99 points, where its score stops. It went on without rewards until the time
  limit, and PPO's score collapsed.
- `missile` ends when the last target falls. It also went on until the time limit.
- `import octax` works after a plain `pip install octax`; it needed OpenCV, from the `gui` extra.
- `train.py` trains the agent given by `agent`; it always trained PPO.
- Training on a fresh install, which crashed with gymnax 1.0 and later.
- The code in tutorial 02 runs.
- `cavern`, `space_flight` and `target_shooter` load without a level number, and `cavern4a` and
  `cavern4b` load. `cavern4` and `cavern7`, listed in the docs, never had a ROM.

---

## [0.1.1] — 2025

### Added
- **22 game environments** across five genre categories
- **LLM-generated curriculum environments** (`target_shooter1/2/3`)
- Gymnax compatibility wrapper (`OctaxGymnaxWrapper`)
- PPO and PQN agent implementations (`octax/agents/`)
- `create_video` rendering utility with phosphor persistence effect
- Batch rendering (`batch_render`) for visualising parallel environments
- Six built-in colour schemes: `octax`, `classic`, `amber`, `white`, `blue`, `retro`
- `play.py` interactive emulator with real-time register inspection and BCD detection
- `scan_with_progress` / `fori_loop_with_progress` utilities for JAX training loops
- CI pipelines for Linux, macOS (Apple Silicon M1 + M2), and Windows
- Sphinx documentation with MyST parser

### Changed
- Modified Worm V4 ROM: added game-over flag patch for clean RL termination
- Modified Cavern ROMs: replaced survival scoring with leftward-progress reward
- Modified Space Flight ROMs: single-life mode for faster episode cycling
- Modified Flight Runner ROM: added game-over flag and score counter

---

## [0.1.0] — 2025

Initial public release.

### Added
- Core CHIP-8 emulator in JAX (`octax/emulator.py`, `octax/state.py`, `octax/decode.py`)
- Full instruction set coverage (35 instructions)
- Modern and legacy mode support for shift / store / jump-with-offset quirks
- `OctaxEnv` — JAX-native RL environment wrapper with JIT-compatible reset/step
- `create_environment` factory for all built-in games
- ROM loading from `roms/` directory
- Frame-skip observation stacking
- `chip8_display_to_rgb` rendering
- `print_metadata` utility
- Comprehensive test suite (`tests/`)
