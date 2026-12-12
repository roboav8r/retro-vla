# retro-vla conventions

Loop: record → curate (FiftyOne) → fine-tune NitroGen → eval → DAgger → retrain. Read `docs/FINDINGS.md` before touching NitroGen, LeRobot or stable-retro code; several upstream docs and defaults are misleading.

## Commands
- `make test`, `make lint`, `make format`, `make check`. Everything runs in the `retro-vla` env.
- Dependencies: edit `requirements.in`, then `make lock`. Never `pip install` ad hoc.

## Rules
- One config file per game in `configs/`. No game-specific or magic numbers in code.
- All action mapping goes through `rvla/actions.py`. Layout: `[buttons(21), j_left(2), j_right(2)]`, sticks in [-1, 1], +Y is down.
- Never edit `third_party/NitroGen` or installed packages. Never import `nitrogen.game_env` (Windows only).
- Checkpoints use NitroGen's exact format: `{"ckpt_config": ..., "model": ...}`.
- Never download or commit ROMs. Ask before any large download.
- Never train and serve on the GPU at once. Check free VRAM first and fail with a clear message.
- Seed everything. Log the config hash and git commit in every dataset and checkpoint.
- Datasets stay local; never push to the Hub.
- Use `Actions.ALL` with stable-retro. One emulator per process.
- FiftyOne: open-source features only. Only use it from this env (separate database).
- Type hints on public functions. Tests needing the ROM, GPU or weights use the `rom`, `gpu`, `weights` markers.
- When you verify an assumption, record it in `docs/FINDINGS.md`. Keep `docs/RUNBOOK.md` current.
