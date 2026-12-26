# Changelog

All notable changes to Octax are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and the project adheres to [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Changed
- The emulator writes memory and the screen once per instruction, on the bytes and pixels the
  instruction touches. Batched over environments with `jax.vmap`, `execute`'s `lax.switch` runs
  every opcode's branch for every environment, and the branches that write memory (FX33, FX55)
  or the screen (00E0, DXYN) each returned a whole new 4 KB memory or 2 KB screen. Games play
  the same (`tests/test_same_game.py`); with 25,600 environments on an NVIDIA L40S, the
  emulator alone steps 3.4 million times a second, against 373 thousand before.
- **Breaking:** `EmulatorState.display` holds the screen one bit a pixel, as 64 `uint32` words
  (bit y of word x is the pixel at (x, y)), instead of `(64, 32)` booleans. `unpack_display`
  gives the old array and `pack_display` the reverse. Observations, `render` and `create_video`
  unpack it themselves; code that reads `state.display` directly, `batch_render`'s callers
  included, unpacks it with `unpack_display`. Clearing the screen, computed for every
  environment at every instruction, now moves 256 bytes instead of 2 KB: with 25,600
  environments the emulator alone steps 8.5 million times a second on an L40S.

### Fixed
- The PPO and PQN agents' convolutions (`octax/agents/`) slide over the screen's rows and
  columns, with the stacked frames as channels. They used to slide over frames and rows, reading
  the 64 columns as channels, and the second and third were one-dimensional (integer kernel
  sizes). The network has about as many parameters as 0.1.1's, but training results differ.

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
