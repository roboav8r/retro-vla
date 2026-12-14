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

Hotkeys: Esc quit, P pause, F5 save state, F8 mark episode bad, F9 reset. HOME on the pad (or SELECT+START, or F1) is "that was bad": it opens the rewind menu described under Coach the model, and what you undo is left out of training. Keyboard fallback: arrows, Z/X/A/S (bottom/right/left/top face buttons), Q/W shoulders, Enter start. All of these are set in `configs/play.yaml`.

Sound plays on the default output device. Use `--mute` to turn it off. If it crackles, raise `audio.latency_ms` in `configs/play.yaml`.

Saved states go to `integrations/<game>/` and stay out of git, so back them up yourself. On exit the script prints frame timing.

To measure the full press-to-screen delay, film the pad and screen together in slow motion (240 fps) and count the frames between the button going down and the character reacting.

## Record and verify

```bash
python scripts/play_human.py --record                 # data/human-<time>/
python scripts/play_human.py --record practice --state eval-1-2-start
python scripts/verify_dataset.py data/human-<time>    # reload, replay, compare every frame
```

What to record for training:

- **Whole passes of the stage, from the start.** Repeat them: variety in how the same rooms go is what the model learns from. At the end of the stage press F9 to begin another pass, or Esc to finish.
- **One pass for validation only**, recorded with `--record val`. Recordings named `val-*` are never trained on; they decide which checkpoint is best.
- **Do not press F8 because you died or got hit.** F8 throws away the whole episode, back to the last F9. The seconds before a death are cut automatically. Use F8 when a pass is useless from end to end.
- Do not start from the `eval-*` states. Those recordings are left out of training.

Each session is its own dataset, about 1.3 GB per hour. A new episode starts after a game over or F9. F8 marks an episode bad (it is still saved). Quit with Esc so the dataset is finished properly.

## Save states and RAM

Save states are not in the repo. In a fresh clone, make your own with F5 at each spot listed under `eval_states` in the config, set the `source` names to match, then run:

```bash
python scripts/make_eval_states.py   # rebuild missing eval states from the config
python scripts/ram_search.py         # find a new RAM variable while playing
```

In the RAM search, play normally and press a key to say how the value changed since your last press: 1 up, 2 down, 3 changed, 4 same, 0 start over. Moving right then pressing 1, standing still then 4, and moving left then 2 usually finds a position in a few rounds. Add the address it prints to `integrations/<game>/data.json` and the name to `ram_vars` in the config.

## Let the model play

Needs the base weights (2.0 GB, non-commercial research use only):

```bash
hf download nvidia/NitroGen ng.pt --revision 584c8dded734d032f07a4bcc0ccb330e703298c4
```

```bash
python scripts/run_policy.py --state eval-1-1-start                    # emulator waits for the model
python scripts/run_policy.py --mode realtime --state eval-1-1-start    # 60 fps, model plans alongside
python scripts/run_policy.py --headless --episodes 3                   # no window, full speed
python scripts/run_policy.py --ckpt runs/<run>/best.pt                 # a fine-tuned checkpoint
```

Every run is recorded to `data/policy-<time>/`, with scores and timing in `run.json`. Esc stops early. Timing settings are in `configs/policy.yaml`. Only one program here may use the GPU at a time; a second one stops with an error.

## Inspect and curate in FiftyOne

```bash
python scripts/fo_load.py --launch                 # add new recordings, open the App
python scripts/fo_load.py --embeddings             # also update the Embeddings dataset (GPU)
python scripts/fo_load.py --maps KEY [KEY ...]     # add heatmaps to episodes, by episode_key (GPU)
python scripts/fo_load.py --maps tagged            # ... or to episodes tagged "maps" in the App
python scripts/fo_load.py --rebuild                # start over; loses tags and edits
```

Recordings still in progress are skipped. Loading again only adds new episodes.

- **Saved views** (top left): `deaths`, `damage`, `idle`, `marked bad`, `model vs human`, and `interventions` once there are any.
- **Episode view:** the Sensor Gauges and Sensor Traces panels follow the video. Click a trace to jump there. Split the panels with the buttons beside the tabs.
- **`frames.focus`** (orange) shows which parts of the screen the model's plan depends on. `frames.attention` (blue) is there for comparison and is misleading: see `docs/FINDINGS.md`.
- **Leave something out of training:** tag an episode, or a segment, `exclude`. Episodes marked bad with F8 carry the tag `bad`; remove it to use them after all.
- **Embeddings:** open the `...-frames` dataset, add the Embeddings panel and pick `frames_umap`.

Then write the training lists:

```bash
python scripts/export_split.py                     # data/splits/latest-{train,val}.json
```

It cuts deaths (with the 2 s before them), idle stretches and anything tagged, keeps only human play and corrections, and never uses episodes that start from an evaluation state. Settings are in `configs/curation.yaml`.

If the gauge panels are missing, run `make plugins`.

## Fine-tune

```bash
python scripts/finetune.py                                # base model + data/splits/latest
python scripts/finetune.py --init runs/<run>/best.pt      # continue from an earlier checkpoint
tensorboard --logdir runs                                 # losses, and F1 per button
```

Settings are in `configs/train.yaml`. Takes about 9 minutes per 1,000 steps and 7 GB of VRAM. Close the model server and other GPU programs first.

Each run writes `runs/<name>-<time>/` with `best.pt` (lowest validation loss), `last.pt` and `run.json` (settings, splits, commit, scores). Checkpoints are 2 GB each, so delete the runs you don't need. Then watch one play:

```bash
python scripts/run_policy.py --ckpt runs/<run>/best.pt --state eval-1-1-start
```

## Evaluate

```bash
python scripts/eval.py base runs/<run>/last.pt          # any number of players
python scripts/eval.py <label> runs/<new>/last.pt       # reuse an earlier report by its label
python scripts/eval.py runs/<run>/last.pt --mode realtime
```

Every player starts from the same 10 eval states, 3 times each, for 60 s of game time (`configs/eval.yaml`), about 10 minutes per player. Reports go to `runs/evals/<size>/` as JSON and CSV, and `comparison.md` holds the table. The first player named is the one the others are compared with. A finished report is reused; `--redo` tests again.

The `human` row scores your own recordings from the moments you passed the same spots. It is a yardstick, not an equal test: you arrived with whatever health you had.

Judge a change by its ± column. Less than about twice the ± is noise.

## Coach the model (DAgger)

```bash
python scripts/round.py review --ckpt runs/<run>/last.pt --round 2    # test it, load the runs
python scripts/dagger.py --ckpt runs/<run>/last.pt --round 2          # you coach it
python scripts/round.py train --ckpt runs/<run>/last.pt --round 2     # train and compare
```

While coaching, the game runs at half speed and the bottom line says who is playing.

| To | Do |
|---|---|
| Take over | Press anything. It works on the next frame |
| Hand back | Press ZR (E on the keyboard), or let go for 45 frames (1.5 s at half speed) |
| "That was bad" | HOME, or SELECT+START, or F1. Then left/right picks the moment, B goes there, up/down and B picks a reason, A skips it |
| Next start point | F10 |
| Same start point again | F9 |
| Throw this episode away | F8 |

(B and A as printed on a Switch Pro Controller: the bottom and right buttons.)

After a rewind the game waits. Play the moment right, then hand back.

- **Take over before it goes wrong, and play until it is safe.** Short taps teach little: a stretch under half a second is dropped.
- **Use ZR to hand back when you can.** Frames at the end with nothing pressed are cut.
- Only your part is trained on, 3 times as often as normal play (`correction_weight`). What you undid is kept but left out.
- To also train on an episode the model played well, tag it `good` in FiftyOne.

To coach exact failures, tag segments `fix` in FiftyOne, or take every death, and start just before them:

```bash
python scripts/export_failures.py                                      # segments tagged "fix"
python scripts/export_failures.py --label death --recording eval-      # or all deaths in tests
python scripts/dagger.py --ckpt runs/<run>/last.pt --round 2 --failures data/failures/latest.json
```

Coaching near failures from the eval states makes later test scores a little generous for those spots.

Rewinding saves the moment as `integrations/<game>/fix-<time>.state`, which works with `--state` everywhere.

Steps for later milestones are added as they are built.
