"""Check the gamepad: guided layout test, report timing, then a live view.

Report timing shows how often the pad sends data and how even that is. It is not the full
press-to-screen delay, which software alone cannot see (docs/RUNBOOK.md has a phone method).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # no window needed
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"

import numpy as np
import pygame

from rvla.actions import BUTTON_PRESS_THRESHOLD, NITROGEN_BUTTONS, split_action
from rvla.config import load_play_config
from rvla.gamepad import first_controller, read_controller, sdl_controller

PROMPTS = {
    "SOUTH": "the BOTTOM face button",
    "EAST": "the RIGHT face button",
    "WEST": "the LEFT face button",
    "NORTH": "the TOP face button",
    "LEFT_SHOULDER": "the left shoulder button (upper)",
    "RIGHT_SHOULDER": "the right shoulder button (upper)",
    "LEFT_TRIGGER": "the left trigger (lower)",
    "RIGHT_TRIGGER": "the right trigger (lower)",
    "BACK": "SELECT / minus",
    "START": "START / plus",
    "GUIDE": "HOME / guide",
    "DPAD_UP": "D-pad UP",
    "DPAD_LEFT": "D-pad LEFT",
}
STICK_PROMPTS = (("Push the LEFT STICK UP", 1, -1), ("Push the LEFT STICK RIGHT", 0, 1))
PROMPT_TIMEOUT = 8.0
STICK_PUSHED = 0.7
TIMING_SECONDS = 8.0


def held(action: np.ndarray) -> set[str]:
    buttons, _, _ = split_action(action)
    return {n for n, v in zip(NITROGEN_BUTTONS, buttons, strict=True) if v > BUTTON_PRESS_THRESHOLD}


def poll(pad, deadzone: float) -> np.ndarray:
    pygame.event.pump()
    if not pad.attached():
        sys.exit("error: the pad disconnected")
    return read_controller(pad, deadzone)


def wait_released(pad, deadzone: float) -> None:
    while True:
        action = poll(pad, deadzone)
        if not held(action) and not action[len(NITROGEN_BUTTONS) :].any():
            return
        time.sleep(0.005)


def layout_test(pad, deadzone: float) -> bool:
    print(f"\n== Layout: press each button when asked ({PROMPT_TIMEOUT:.0f} s each) ==")
    ok = True
    for expected, prompt in PROMPTS.items():
        wait_released(pad, deadzone)
        print(f"  Press {prompt:36s}", end="", flush=True)
        deadline, got = time.monotonic() + PROMPT_TIMEOUT, set()
        while not got and time.monotonic() < deadline:
            got = held(poll(pad, deadzone))
            time.sleep(0.002)
        good = got == {expected}
        ok &= good
        print("ok" if good else f"MISMATCH: expected {expected}, got {sorted(got) or 'nothing'}")
    for prompt, axis, sign in STICK_PROMPTS:
        wait_released(pad, deadzone)
        print(f"  {prompt:42s}", end="", flush=True)
        deadline, stick = time.monotonic() + PROMPT_TIMEOUT, np.zeros(2)
        while np.hypot(*stick) < STICK_PUSHED and time.monotonic() < deadline:
            stick = split_action(poll(pad, deadzone))[1]
            time.sleep(0.002)
        good = stick[axis] * sign > abs(stick[1 - axis])
        ok &= bool(good)
        print("ok" if good else f"MISMATCH: got x={stick[0]:+.2f} y={stick[1]:+.2f}")
    return ok


def timing_test() -> None:
    print(f"\n== Report timing: keep ROTATING the left stick for {TIMING_SECONDS:.0f} s ==")
    pygame.event.clear()
    arrivals, end = [], time.perf_counter() + TIMING_SECONDS
    while (now := time.perf_counter()) < end:
        if any(e.type == pygame.CONTROLLERAXISMOTION for e in pygame.event.get()):
            arrivals.append(now)
        time.sleep(0.0002)
    if len(arrivals) < 50:
        print("  Too little stick movement to measure.")
        return
    ms = np.diff(arrivals) * 1000
    p50, p95, p99 = np.percentile(ms, (50, 95, 99))
    print(f"  {len(ms)} intervals: p50 {p50:.1f} ms, p95 {p95:.1f} ms, p99 {p99:.1f} ms,")
    print(f"  max {ms.max():.1f} ms. On average this adds about {p50 / 2:.1f} ms of input delay.")


def live_view(pad, deadzone: float) -> None:
    print("\n== Live view (Ctrl+C to quit) ==")
    try:
        while True:
            action = poll(pad, deadzone)
            _, (lx, ly), (rx, ry) = split_action(action)
            names = " ".join(sorted(held(action))) or "-"
            print(f"\r  L({lx:+.2f},{ly:+.2f}) R({rx:+.2f},{ry:+.2f}) {names:60.60s}", end="")
            time.sleep(1 / 60)
    except KeyboardInterrupt:
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="skip the tests, show the live view")
    args = parser.parse_args()
    deadzone = load_play_config().pad.deadzone

    pygame.display.init()
    sdl_controller.init()
    pad = first_controller()
    if pad is None:
        print("error: no gamepad found. Turn it on and check it is connected.", file=sys.stderr)
        return 1
    print(f"Pad: {pad.name}")
    if not args.live:
        ok = layout_test(pad, deadzone)
        print("Layout OK" if ok else "Layout has mismatches (see above)")
        timing_test()
    live_view(pad, deadzone)
    return 0


if __name__ == "__main__":
    sys.exit(main())
