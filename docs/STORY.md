# The story so far

Source notes for a blog post or video. Covers 12 to 13 December 2026, up to the point where coaching is built but not yet used. Full evidence is in [FINDINGS.md](FINDINGS.md).

**In one paragraph:** We took NitroGen, a model that learned to play games by watching videos, and tried to teach it Super Castlevania IV with about an hour of one person's play on a single desktop GPU. Fine-tuning took minutes and visibly changed how it plays. Three times more practice data made it better at predicting what the person would press, but we could not show that it played better. Our early test also made the results look stronger than they were. The likely lesson: copying good play does not teach a model to recover from its own mistakes. So next, the person coaches it while it plays.

## What we built

A loop on one PC (RTX 4070 SUPER, 12 GB): record play, curate it in FiftyOne, fine-tune, test in the emulator, correct, repeat.

| When | What happened |
|---|---|
| Day 1 | Emulator, gamepad, recorder with exact replay. First human recordings. Base model plays with no training on the game |
| Day 1, evening | Recordings searchable in FiftyOne, with heatmaps of what the model looks at |
| Day 2, midday | First fine-tune, on 15.6 minutes of play. It looks like a clear win |
| Day 2, evening | Round 1: 43 minutes of play. Predicts better, does not measurably play better |
| Day 2, night | A longer, fairer test shrinks the win. Coaching tool built |

## The numbers

**Data**

| | Minutes | Notes |
|---|---|---|
| Recorded by the person | 60.6 | 23 episodes, 1.5 GB |
| Used for training | 43.0 | About 33 of them in Stage 1: four full passes and five boss fights |
| Used for validation | 5.7 | One full Stage 1 pass, never trained on |
| Model play recorded in tests | 90 | 3 players x 30 runs x 60 s |

About a fifth of the human play was cut: failed attempts, the seconds before deaths, and standing still.

**Training**

| | First fine-tune | Round 1 |
|---|---|---|
| Training data | 15.6 min (10 in Stage 1) | 43.0 min (33 in Stage 1) |
| Examples (a frame and the next 18 actions) | 46,054 | 123,356 |
| Steps, at 64 examples each | 2,000 | 4,000 |
| Passes over the data | 2.8 | 2.1 |
| Time | 16 min | 31 min |

The model has 494M parameters. We trained 178M and left its vision part frozen. Counting the side experiments, all training so far adds up to about 78 minutes of GPU time, at 6.7 GB of memory.

**Results**

Predicting the person, on the pass neither model trained on:

| | Base | First fine-tune | Round 1 |
|---|---|---|---|
| Frames with exactly the same buttons | 31% | 49% | 53% |

Actually playing, 60 seconds from each of 10 spots in Stage 1, 3 tries each:

| | Base | First fine-tune | Round 1 | Person |
|---|---|---|---|---|
| New ground covered (pixels) | 633 | 577 | 714 | 1,027 |
| Sections gained per run | 0.10 | 0.27 | 0.33 | 0.74 |
| Damage per 1,000 frames | 3.4 | 5.2 | 6.1 | 1.6 |
| Deaths per run | 0.67 | 0.87 | 0.90 | 0.21 |

- **Solid:** both fine-tuned models get into new sections more often than the base model (+0.17 ± 0.06 and +0.23 ± 0.07).
- **Not shown:** that either covers more ground (-56 ± 92 and +81 ± 105).
- **A warning sign:** round 1 takes more damage than the base model (+2.6 ± 1.2).
- **The person's row** comes from their own passes through the same spots, so it is a yardstick and not an equal test.

(± is one standard error over the 10 spots. Less than about twice that is noise.)

## What we learned

### About data

1. **A little data changes behavior fast.** Sixteen minutes of play and sixteen minutes of training moved exact button matches from 31% to 49%.
2. **More of the same data paid off less.** Three times the Stage 1 play added 4 more points of matching and no measurable gain in play. Round 1 also trained for longer, so this compares two recipes, not data alone.
3. **The kind of data probably matters more than the amount.** Our recordings show good play from good positions. The model drifts into places the person never was, with nothing to copy there. This is the classic weakness of learning by imitation, and it fits what we see, but we have not proved it is the cause.
4. **Minutes overstate how much there is to learn from.** 123,356 examples sounds like a lot, but neighboring frames are nearly identical. For most rooms it is about four tries.
5. **What is rare is not learned.** The sub-weapon is pressed in under 1% of frames, and the model never uses it at the right moment.
6. **Curation is part of the data.** Deaths, idle stretches and bad attempts are cut before training, and every recording can be replayed frame for frame, so we know that the buttons and pictures line up.

### About the model

1. **What it already knew got it only so far.** With no training on this game it walks, whips and jumps, and gets past some obstacles. It was no better at covering ground than holding right, though it took less damage (less than half in our first test, about two thirds in a later one).
2. **It can learn this game.** Trained on one 13-second clip, it reproduced 94% of frames exactly. So the problem is not that it cannot represent good play.
3. **It has no memory.** It sees one frame at a time. It cannot tell whether a platform is rising or falling, or how long it has been stuck. That may become the next ceiling; we have not tested it.
4. **It came with habits.** It steers with the analog stick, while the person uses the D-pad. We translate D-pad presses into stick movements for training. That did slightly better, within noise.
5. **Longer training is not the answer for now.** Round 1 stopped improving on the validation pass halfway through.

### About measuring

This may be the most useful part for other people.

1. **Our first result was too good.** With 3 tries per spot, the first fine-tune seemed to take less than half the base model's damage. With 6 tries it was 30% less.
2. **The length of the test changed the conclusion.** Over 20 seconds, fine-tuning clearly covered more ground. Over 60 seconds the advantage was gone.
3. **Compare with something silly.** Holding right scored 401 pixels in the 20-second test. Our fine-tuned models scored 409 and 443. Without that row we would have celebrated.
4. **Predicting the person is not the same as playing well.** Round 1 is better at the first, and not measurably at the second.

## Good moments to tell

- The model beat the Stage 1 boss on its own, after training on a single pass through the stage. It was started at the boss, and this is rare: in the 20-second test, the two fine-tuned models won one of twelve tries between them.
- The attention heatmap everyone expects to see turned out to be misleading: it stares at blank background. Covering parts of the screen and watching the plan change worked instead, and that usually lights up the player.
- FiftyOne deleted our whole dataset index because a field name contained `_state`. The recordings were safe and the index was rebuilt. The fix was renaming the field.
- The hero number shrank twice, because we kept making the test fairer.

## How this shapes what comes next

**Coaching, not more full passes.** The model plays at half speed. The person takes over the moment it goes wrong, or rewinds and shows it the right way. That gives examples from exactly the places where it fails, and they count three times as much in training.

1. **Coach round 2**, about 20 minutes over nine start points, then train and run the same 60-second test.
2. **What would count as success:** lower damage and fewer deaths than round 1 by more than twice the ±, and fewer takeovers per minute from one round to the next.
3. **Test the data question properly.** Train on 10, 20 and 43 minutes with the same number of steps, then compare 20 minutes of coaching with 20 minutes of extra normal play. That comparison would be the strongest chart in the post.
4. **If coaching does not help,** look at the model: more than one frame of input, or training the vision part as well.

## Before publishing

- **Do not claim** that more data does not help, that fine-tuning makes it better overall, or that it generalizes. Each model was trained once, on one stage, by one person, and the tests use the same stage it trained on.
- **Do not mix the two tests.** The 20-second and 60-second numbers are not comparable.
- **Check the licenses.** NitroGen is for non-commercial research only, which matters for a monetized video. The game footage is copyrighted too.
- **Footage to capture:** base model, first fine-tune and round 1 side by side from the same spot; the boss win; a rewind and correction; the focus heatmap; the FiftyOne embeddings map. All test runs are already recorded in `data/eval-*`, and the boss win is `data/policy-20261213-171220`.
