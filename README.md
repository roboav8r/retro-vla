# retro-vla

Teach [NitroGen](https://github.com/MineDojo/NitroGen) to play retro games: record gameplay, curate it in [FiftyOne](https://github.com/voxel51/fiftyone), fine-tune, evaluate in an emulator, correct the model's mistakes, and repeat. The first game is Super Castlevania IV (SNES).

**License note:** NitroGen's license allows non-commercial research only. That covers its weights and any checkpoint fine-tuned from them.

**ROMs are not included.** You need your own copy of the game.

## Status

Under construction. The environment, config and action mapping are in place.

## Setup

You need Linux, an NVIDIA GPU (built for 12 GB of VRAM), Mamba and `uv`.

```bash
git clone --recurse-submodules <this repo> && cd retro-vla
make env && make check && make test
```

## Docs

- [docs/RUNBOOK.md](docs/RUNBOOK.md): commands for each step
- [docs/FINDINGS.md](docs/FINDINGS.md): what we verified about the tools, and why versions are pinned
