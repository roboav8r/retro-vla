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

Steps for later milestones are added as they are built.
