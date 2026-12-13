# Runbook

Commands for each step of the loop. Run from the repo root with `mamba activate retro-vla`.

## Set up

```bash
make env     # create the env, install NitroGen and this package, isolate FiftyOne
make check   # should print True
make test
make lint
```

Needs about 12 GB of disk. After rebuilding the env, import the ROM again.

To change a dependency, edit `requirements.in`, run `make lock`, then rebuild the env.

## Import the ROM

```bash
python scripts/import_rom.py "roms/Super Castlevania IV (USA).sfc"
python scripts/random_agent.py     # 1,000 headless frames; prints health, lives, magic, score
```

## Gamepad and human play

```bash
python scripts/check_gamepad.py          # guided layout test, report timing, live view
python scripts/check_gamepad.py --live   # live view only
python scripts/play_human.py
python scripts/play_human.py --state <name>   # start from a saved state
```

Hotkeys: Esc quit, P pause, F5 save state, F8 mark episode bad, F9 reset. Keyboard fallback: arrows, Z/X/A/S (bottom/right/left/top face buttons), Q/W shoulders, Enter start. All of these are set in `configs/play.yaml`.

Sound plays on the default output device. Use `--mute` to turn it off. If it crackles, raise `audio.latency_ms` in `configs/play.yaml`.

Saved states go to `integrations/<game>/`. On exit the script prints frame timing.

To measure the full press-to-screen delay, film the pad and screen together in slow motion (240 fps) and count the frames between the button going down and the character reacting.

Steps for later milestones are added as they are built.
