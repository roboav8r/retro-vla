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
- **Stick Y: positive is down.** `game_env.py` negates Y before sending it to XInput, where positive is up. *To confirm in M5.*
- **`action_shift` = 3 against immediate execution.** Training targets start 3 steps after the frame, but `play.py` runs the chunk at once, so actions land early. *M5 compares aligned and immediate execution, and offset 2 against 3.* (`cfg.py` asserts shift >= 1, which suggests their `action[i]` is the one that produced `frame[i]`. Ours is the one taken after it, so their 3 may be our 2.)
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

## Planned: attention overlay (after M5)

- NitroGen's action tokens cross-attend to the 256 image tokens (a 16x16 patch grid) in DiT blocks 0, 2, 4 and 6, so there is a natural heatmap per planned action. Capture it with hooks in our package and store it as a frame-level `fo.Heatmap` in M6.
- Attention shows where the model looked, not what caused the action, and the tokens have already been mixed by the vision tower and the VL layers. Pair it with an occlusion test before drawing conclusions.

## Still open

- Latency and VRAM for inference (M5) and for each freezing option (M7)
- Whether NitroGen steers 2D games with the stick or the D-pad (M5)
