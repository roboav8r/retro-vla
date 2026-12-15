# retro-vla

Teach [NitroGen](https://github.com/MineDojo/NitroGen) to play retro games: record gameplay, curate it in [FiftyOne](https://github.com/voxel51/fiftyone), fine-tune, evaluate in an emulator, correct the model's mistakes, and repeat. The first game is Super Castlevania IV (SNES).

**License note:** NitroGen's license allows non-commercial research only. That covers its weights and any checkpoint fine-tuned from them.

**ROMs and save states are not included.** You need your own copy of the game, and you make your own saves while playing. The evaluation states in `configs/castlevania4.yaml` are built from saves that are not published, so record your own and update the `source` names there.

## Status

Work in progress.

- **Working:** human play with a gamepad, recording with exact replay, zero-shot NitroGen play, FiftyOne curation with training splits, fine-tuning, evaluation, and coaching (DAgger) with live takeover and rewind.
- **Not built yet:** our own FiftyOne plugins.

## Setup

You need Linux, an NVIDIA GPU (built for 12 GB of VRAM), Mamba and `uv`.

```bash
git clone --recurse-submodules <this repo> && cd retro-vla
make env && make check && make test
```

## Docs

- [docs/RUNBOOK.md](docs/RUNBOOK.md): commands for each step
- [docs/FINDINGS.md](docs/FINDINGS.md): what we verified about the tools, and why versions are pinned
- [docs/STORY.md](docs/STORY.md): what we did and learned so far, as notes for a write-up
