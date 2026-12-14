# Findings

What was checked, how, and what it means for this repo. Add to this file whenever an assumption is tested.

## NitroGen (commit `3260844`)

| Fact | Value | Source |
|---|---|---|
| Game mapping | None, so the checkpoint is unconditional and `from_ckpt` never calls `input()` | `ckpt_config` in `ng.pt` |
| Context frames | 1 (`frame_per_sample`) | same |
| Chunk length | 18 actions (`action_per_chunk`, `action_horizon`) | same |
| `action_shift` | 3 | same |
| Flow steps | 16 (`num_inference_timesteps`) | same |
| dtype | float32 weights, run under bf16 autocast | same, `inference_session.py` |
| Vision encoder | `google/siglip2-large-patch16-256` | same |
| `action_downsample_ratio` | 1, hard-coded | `inference_session.py` |
| Parameters | 493.6M: vision 316.0M, DiT 122.0M, VL mixer 50.4M, action encoder/decoder 4.2M, position embedding 1.0M | tensor shapes in `ng.pt` |

The config was read with HTTP range requests and a restricted unpickler, without downloading the weights.

- **Action layout is `[buttons(21), j_left(2), j_right(2)]`.** `NitrogenTokenizer.pack_actions` and `unpack_actions` (with `old_layout=false`) both use it. `NitroGen.pack_actions` puts sticks first, but nothing calls it. The `old_layout` docstring also has it backwards. Pinned in `tests/test_actions.py`.
- **Stick Y: positive is down.** `game_env.py` negates Y before sending it to XInput, where positive is up. Zero-shot play is consistent with this but does not prove it: see M5 below.
- **`action_shift` = 3 against immediate execution.** Training targets start 3 steps after the frame, but `play.py` runs the chunk at once, so actions land early. M5 could not tell the options apart (below). (`cfg.py` asserts shift >= 1, which suggests their `action[i]` is the one that produced `frame[i]`. Ours is the one taken after it, so their 3 may be our 2.)
- **Game conditioning does not work in training.** `encode()` emits `game_ids`, but `forward()` reads `game_id`. No effect while unconditional.
- **Gradient checkpointing is only a flag** on the DiT and VL mixer. Their `forward` never uses it.
- **`set_trainable_parameters` always freezes vision layer 11.** That is the last layer of a 12-layer SigLIP, but the middle of this 24-layer one. Matters only if we unfreeze vision.
- **`scripts/serve.py` binds `tcp://*` and unpickles requests**, so anyone who can reach the port can run code. We use our own localhost-only server.

## Dependencies

- **`transformers==5.4.0`.** NitroGen uses `SiglipVisionModel(...).vision_model`, which is present in 5.4.0 and gone in 5.6.0. LeRobot 0.7.1 needs `huggingface-hub>=1.31`, which rules out transformers 4.x. LeRobot's own `transformers` pin (5.22) is in an extra we don't install.
- **NitroGen is installed with `--no-deps`.** It asks for `opencv-python`, which clashes with the `opencv-python-headless` that LeRobot and FiftyOne need, and for `pyautogui`, which only its Windows code uses.
- Everything else is resolved in `requirements.lock`.

## stable-retro 1.0.2

- **The default `Actions.FILTERED` drops START and SELECT**, because the SNES core's list of allowed combos leaves them out. We use `Actions.ALL`.
- `Integrations.ALL` looks in custom paths before the stable ones, so our `data.json` wins and the ROM is still found in the installed package. Rebuilding the env means importing the ROM again.
- `env.reset()` loads the state and then advances one frame.
- One emulator per process.

- Castlevania IV runs at about 2,200 fps headless. Frames are 224x256. Resets and mid-episode snapshot restores replay bit-exactly (`tests/test_env.py`).
- `em.get_state()` takes 0.02 ms and returns 430 KB, so the rolling state buffer costs almost nothing.
- `health` (16 = full), `lives` and `magic` (hearts) track the game. `lives` is the on-screen P count plus 1. `score` is the on-screen score divided by 10.
- Random agents must not press START: it pauses the game and every variable freezes.

## Castlevania IV RAM (M3)

Offsets from `0x7E0000`. Found from 28 saves across Stage 1 plus scripted movement.

| Variable | Offset | Evidence |
|---|---|---|
| `section` | `0x0086` | Counts 0 to 7 through Stage 1, then 8 on the Stage 2 map. Finer than the on-screen block: 0-1 = 1-1, 2-4 = 1-2, 5-7 = 1-3 |
| `x` | `0x054A` | Rises walking right, falls walking left. Restarts in each section, except 6 to 7, which share coordinates |
| `y` | `0x054E` | 165 to 122 and back in a jump. Smaller is higher |
| `camera_x` | `0x1280` | Matches measured screen scrolling. Sits 128 px behind `x` away from the edges |
| `boss_health` | `0x13F6` | 16 = full. Dropped when a scripted whip hit landed; 0 after the boss died |
| `time` | `0x13F0` | The on-screen timer, stored as BCD |

- No byte equals the on-screen block number, so the config maps `section` to it. Later stages need entries added.
- `section` then `x` is a good progress measure in Stage 1, which runs left to right. Later stages also scroll vertically or leftwards, so check this again there.
- Vertical camera position has not been looked for: nothing in Stage 1 was used to test it.

- **Death:** `health` falls to 0, `lives` drops about 147 frames later, and `health` refills 16 frames after that (9 deaths in human play). The one fall by the model showed `health` reach 0 only when the life was lost, so the lead-up matters.

## Castlevania IV controls

- B jumps and Y whips (each button pressed alone from the start state).
- R uses the sub-weapon (confirmed in human play). A, X and L did nothing when pressed alone at the start.

## Audio

- The core gives about 532 stereo int16 samples per frame at 32,040 Hz, and the count varies (519 to 586; sometimes 0). `rvla/audio.py` buffers 50 ms and stretches by up to 0.5% to stay in step with the sound card.

## Window and frame timing

- pygame's default window surface blocks on the 100 Hz monitor's refresh and made up to 59 of 900 frames late. A `pygame._sdl2.video.Renderer` with `vsync=False` had none late in three runs of 900, at p99 16.7 ms.
- SDL maps Nintendo-style pads by label unless `SDL_GAMECONTROLLER_USE_BUTTON_LABELS=0` is set before it starts. `rvla/gamepad.py` sets it.

## Gamepad

- Switch Pro Controller over Bluetooth (`hid_nintendo` driver). With positional mapping on, all face buttons, shoulders, triggers, SELECT, START, HOME, D-pad up/left and left stick directions read correctly (`scripts/check_gamepad.py`, 2026-12-12).
- SDL exposes HOME as GUIDE, so it can be the "that was bad" button.
- Reports arrive every 10.5 ms (p50), 14.0 ms (p95), 17.6 ms (p99), adding about 5 ms of input delay on average. There was one 1.2 s gap in 8 s, cause unknown: a pause in stick movement or a Bluetooth dropout. Full press-to-screen delay is not measured.

## LeRobot 0.7.1

- v3 datasets pack many episodes into one mp4.
- Video settings, measured on 1,200 frames from three rooms:

  | H.264 setting | GB per hour | Worst / mean PSNR | Random read |
  |---|---|---|---|
  | 4:2:0, crf 12, keyframe every 2 (LeRobot's default layout) | 3.2 | 24 / 29 dB | 2.4 ms |
  | 4:4:4, crf 12, every 2 | 4.6 | 32 / 37 dB | 3.7 ms |
  | **4:4:4, crf 0, every 30 (used)** | **1.3** | **52 / 55 dB** | **8.2 ms** |

- The streaming encoder drops frames by default when it falls behind (`encoder_drop_on_full=True`), which would break frame/action alignment.

## FiftyOne 1.22.1

- **There is a native `fo.types.LeRobotDataset` importer, and we don't use it.** It reads episode metadata only (index, task, length, fps) and creates no frame-level fields, so actions, RAM variables and flags would not be queryable.
- A newer FiftyOne can migrate a shared database so that older versions can't open it. `make env` gives this env its own database and plugin directories.
- Sensor-sync plugin: a `vector` gauge shows one scalar per channel, not x/y. Stick axes use `signed` gauges.

- **Never name a field with `_state` in it.** When a saved view is deleted, FiftyOne checks whether the text of the view contains `_state` to decide if a temporary dataset sits behind it (`_handle_delete_generated_saved_view` in `core/dataset.py`). A view filtering on our old `start_state` field matched, so FiftyOne marked the *main* dataset as temporary and deleted it, tags included, at the next clean-up. The field is now `started_from`, `save_views` checks the flag, and `tests/test_fo_dataset.py` covers it. Saved views that people make are equally at risk if a field like that returns.
- **The gauge plugin does not follow playback in 1.22 without a fix.** It reads a timeline that the episode view no longer creates. `scripts/patch_sync_plugin.py` connects it to the player object (`modalLooker`: `frameNumber`, `subscribeToState`, `seekToFrame`). Our own HUD in M10 should use the same route.
- FiftyOne cannot infer the type of a field whose values are all empty, so those are declared.

## What the model depends on (M6)

- **Attention is not a useful picture of this model.** Cross-attention from the planned actions to the image patches (DiT blocks 0, 2, 4, 6) lands on blank background and stays on one patch at the left edge for whole episodes, as "register" tokens do in other vision transformers. Its correlation with the occlusion test below was -0.05 to -0.24 on 8 frames.
- **Occlusion is.** `focus` grays out each cell of an 8x8 grid and measures how much the planned actions change. It usually highlights the player, and sometimes enemies.
- **One noise seed is not enough.** Maps of the same frame from two seeds correlate between -0.08 and 0.81. Averaged over 8 seeds with 2 flow steps, they correlate 0.79 to 0.96 with a 16-seed, 16-step reference, at about 1 s per map.
- Each map is scaled to its own maximum, so compare places within a frame, not brightness between frames. `focus_strength` holds the maximum.

## NitroGen zero-shot (M5)

- **Our loader and sampler match upstream.** On one test frame with the same noise, buttons are equal and sticks agree to 1e-6 (`tests/test_policy.py`). The vision tower is built from its config, so the 3.5 GB SigLIP2 weights are not needed.
- **Latency is 57 ms per chunk (p95 64 ms); upstream code takes 82 ms.** Upstream reruns the vision-language layers at every flow step although their input never changes. Ours runs them once.
- **VRAM: 2.0 GB** reserved by PyTorch at peak, not counting the CUDA context.
- **Real time holds 60 fps.** Two 60 s runs: no late frames, latency 83 ms p50 and 116 ms max (the reply is checked once per frame, so this rounds up), only the first 4 to 6 frames had no planned action, actions were 10 frames old at p50 and 18 at most. Run without a visible window, because a person was recording at the time.
- **Execution settings made no measurable difference.** 10 eval states x 3 seeds, 1,200 frames each, step-locked. Distance is new ground covered, in pixels:

  | Setting | Distance | Against offset 2 | Damage |
  |---|---|---|---|
  | offset 2, replan every 12 (default) | 293 | | 6.1 |
  | offset 3, replan 12 | 286 | -6 ± 30 | 5.0 |
  | offset 0, replan 12 | 313 | +20 ± 33 | 4.3 |
  | offset 0, replan 18 (as `play.py`) | 260 | -33 ± 28 | 6.0 |
  | offset 2, replan 6 | 269 | -24 ± 25 | 5.0 |
  | offset 2, replan 12, pillarboxed to 16:9 | 244 | -49 ± 31 | 4.4 |
  | hold right (10 runs, no model) | 352 | | 14.1 |

  ± is one standard error of the paired difference. Offset 2 stays the default because it follows the training layout, not because it won. Offset 2 against 3 is still open.
- **The base model is weak here.** Holding right covers about as much ground, though the model takes less than half the damage and gets past spots where holding right gets stuck (river, fence, gates, ledges). It never got near finishing the stage.
- **It steers mostly with the stick.** Stick right 25% of frames and left 8%, against D-pad right 3% and left 1%. It whips (WEST) 19% and jumps (SOUTH) 9% of the time. Human recordings so far are almost entirely D-pad, so fine-tuning also has to move the model from one to the other. We convert directions in the training data to the stick: see M7.
- **Stick Y:** past the threshold it is positive 8.7% and negative 3.1% of the time; D-pad down and up are 0.7% and 0.3%. The matching ratio fits positive = down.

## Fine-tuning (M7)

- **Targets are aligned.** Each sample's decoded chunk gives exactly the emulator buttons of frames t+2 to t+19, and its image is frame t as seen live (`tests/test_train.py`, on fresh recordings).
- **The pipeline can memorize.** On one 779-frame episode, 1,200 steps at a learning rate of 2e-4 without image shift gave exactly the right emulator buttons on 94% of frames.
- **NitroGen's own `serve.py` loads our checkpoints** (95.5% exact on 21 chunks of that episode). It needs the full SigLIP2 weights. Run it in a network namespace (`unshare -rn`), because it unpickles whatever reaches its port.
- **Cost with the vision tower frozen:** 178M trainable parameters, 6.7 GB peak VRAM, 2.05 steps/s at 64 chunks per step. The GPU is the limit, not video decoding. No gradient checkpointing needed.
- **The 50% activity filter** drops 17% of the training chunks.
- **First real runs.** 15.6 min of play, of which one pass through Stage 1; 2,000 steps. Tested from the 10 eval states x 3 seeds, 1,200 frames or until a death, step-locked. Holding right is deterministic, so it has 10 runs, not 30:

  | Model | Distance | Against base | Damage per 1,000 frames | Deaths | Reached the next section |
  |---|---|---|---|---|---|
  | base | 312 | | 6.0 | 8/30 | 2/30 |
  | stick, best validation loss (step 500) | 462 | +150 ± 26 | 5.5 | 5/30 | 4/30 |
  | stick, last (step 2,000) | 414 | +102 ± 46 | 2.6 | 2/30 | 6/30 |
  | D-pad, best validation loss (step 1,000) | 387 | +75 ± 47 | 4.8 | 6/30 | 5/30 |
  | D-pad, last (step 2,000) | 384 | +72 ± 60 | 4.2 | 4/30 | 5/30 |
  | hold right | 401 | | 9.1 | 3/10 | 0/10 |

  ± is one standard error over the 10 states. The distance rule differs a little from the M5 table, so compare within a table only.
- **Fine-tuning helps, but distance alone does not separate it from holding right.** It takes less damage and gets through obstacles that stop holding right. The training data passes through these same places, so this shows learning the stage, not generalizing.
- **Stick targets are the default.** They did better than D-pad here, but the gap is within noise and each was trained once.
- **Validation loss is a poor guide so far.** It bottoms out around step 500 while play kept getting safer. The validation set was all Stage 2. Judge checkpoints by playing them until there is Stage 1 validation data.

### Round 1: more Stage 1 data

43.0 min of play (four Stage 1 passes, five boss fights, some Stage 2), 4,000 steps from the base model, and a full Stage 1 pass for validation. Same test as above with 6 seeds, so 60 runs each:

| Model | Distance | Damage per 1,000 frames | Deaths | Reached the next section | Loss / exact match on the new validation pass |
|---|---|---|---|---|---|
| base | 306 | 4.7 | 11 | 4 | 0.0186 / 31% |
| first fine-tune (15.6 min), last | 409 | 3.3 | 4 | 9 | 0.0147 / 49% |
| round 1, best validation loss (step 2,000) | 428 | 5.4 | 9 | 8 | 0.0123 / 55% |
| round 1, last (step 4,000) | 443 | 3.8 | 8 | 9 | 0.0123 / 53% |

- **More data predicts a person better but did not measurably play better.** Distance against the first fine-tune is +34 ± 49 (one standard error over 10 states); deaths are 8 against 4, also within noise. Both beat the base model on distance.
- **Three seeds flattered the first fine-tune.** With six, its damage is 30% below the base model's, not half, and the base model's deaths fell from 27% to 18% of runs. Use at least 6 seeds.
- By state, the 1-2 start improved most (219 to 506) and the bridge got worse (623 to 399). These were picked after looking, so treat them as hints.
- Loss is flat from about step 2,000, so longer training on this data is unlikely to help.
- The sub-weapon is never predicted at the right time (F1 of 0 for R). It is pressed in under 1% of frames.
- One run beat the boss from the test state, and so did one earlier run of the first fine-tune.

## Evaluation (M8)

- **60 s per run tells a different story from 20 s.** 10 eval states x 3 seeds, step-locked, full budget even after deaths; the change is against the base model, ± one standard error over states:

  | Player | Distance | Sections gained | Damage per 1,000 frames | Deaths |
  |---|---|---|---|---|
  | base | 633 | 0.10 | 3.4 | 0.67 |
  | first fine-tune | 577 (-56 ± 92) | 0.27 (+0.17 ± 0.06) | 5.2 (+1.7 ± 1.4) | 0.87 (+0.20 ± 0.22) |
  | round 1 | 714 (+81 ± 105) | 0.33 (+0.23 ± 0.07) | 6.1 (+2.6 ± 1.2) | 0.90 (+0.23 ± 0.19) |
  | human (from own passes) | 1,027 (+394 ± 116) | 0.74 (+0.64 ± 0.11) | 1.6 (-1.9 ± 0.7) | 0.21 (-0.45 ± 0.13) |

- The fine-tuned models reach new sections more often, but do not clearly cover more ground, and round 1 takes more damage. The gains in the 20 s test do not last. That fits errors piling up once the model is somewhere the recordings never were, which is what coaching targets. It is not proof of that cause.
- One player takes about 10 minutes to test.

## Coaching (M9)

- **Planning during takeovers costs nothing noticeable.** With the real model at half speed: 30.00 fps, no late frames, 0.4% of frames without a plan. Run without a visible window; not yet measured at full speed with one.
- A flag-rewind-correct-hand back session replays exactly, parent and child, and the saved `fix-*` state equals the state the correction starts from.
- `point_at` rebuilds any recorded moment by replaying from the start of its episode, so no save near a failure is needed. A new environment must be reset before it can be stepped, even after `set_state`.

## Stage 2

- `section` 8 is 2-1 and 9 is 2-2. 10 and 11 are 2-3. 12 starts on the Stage 3 map.
- **`x` is not a progress measure in 2-1:** saves made in order read 1288, 1914, 1778, 1627, 2542, because the route doubles back. Fix before using Stage 2 states for evaluation.

## Still open

- VRAM and speed with vision layers unfrozen. The option exists (`optim.vision_layers`) but has not been run
- Whether validation loss can pick checkpoints at all: it did not separate steps 2,000 and 4,000, and play did not clearly either
- Execution offset 2 against 3
