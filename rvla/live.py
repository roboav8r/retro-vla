"""The interactive loop shared by human play and coaching: window, hotkeys, sound, rewind."""

from __future__ import annotations

import time
from collections.abc import Callable

import pygame

from rvla.audio import open_audio
from rvla.config import PlayConfig
from rvla.env import GameEnv
from rvla.events import EventType
from rvla.gamepad import HumanInput, is_flag_pressed, is_human_active
from rvla.rewind import Choice, Presses, RewindMenu
from rvla.session import Session
from rvla.ui import Pacer, Window

_MESSAGE_SECONDS = 2.0


class LiveLoop:
    """Runs a session in a window until the player quits.

    ``on_rewind`` runs after every rewind, and ``on_next`` when the player asks for the next
    start point. ``status`` gives a line that is always shown.
    """

    def __init__(
        self,
        session: Session,
        env: GameEnv,
        human: HumanInput,
        window: Window,
        play: PlayConfig,
        speed: float = 1.0,
        sound: bool = True,
        on_rewind: Callable[[], None] = lambda: None,
        on_next: Callable[[], None] | None = None,
        status: Callable[[], str] | None = None,
    ) -> None:
        self._session, self._env = session, env
        self._human, self._window, self._play = human, window, play
        self._on_rewind, self._on_next, self._status = on_rewind, on_next, status
        self._fps = env.config.game.fps
        self.pacer = Pacer(self._fps * speed)
        # Slowed-down sound would have to be stretched, so only full speed has any.
        self._audio = None
        if sound and speed == 1.0:
            self._audio = open_audio(env.audio_rate, env.native_fps, self._fps, play.audio)
        self._hotkeys = {pygame.key.key_code(key): name for name, key in play.hotkeys}
        self._running, self._paused = True, False
        self._menu: RewindMenu | None = None
        self._presses: Presses | None = None
        self._waiting: str | None = None
        self._released = False
        self._flag_was_held = True
        self._message, self._message_until = "", 0.0
        self.frames = 0

    def wait_for_player(self, text: str) -> None:
        """Hold the game still until the player presses something."""
        self._waiting, self._released = text, False

    def notify(self, text: str) -> None:
        """Show a message for a moment, and print it."""
        print(text)
        self._message, self._message_until = text, time.monotonic() + _MESSAGE_SECONDS

    def run(self, max_frames: int | None = None) -> None:
        """Play until the player quits. Ends the last episode."""
        self._window.show(self._session.frame)  # the first draw can stall
        self.pacer.restart()
        while self._running and (max_frames is None or self.frames < max_frames):
            self.tick()
            self.pacer.wait()
        self._session.end_episode()

    def close(self) -> None:
        if self._audio:
            print(f"Sound: {self._audio.queue.underruns} dropouts")
            self._audio.close()
            self._audio = None

    def tick(self) -> None:
        """One pass: input, at most one game frame, one drawn frame."""
        events = pygame.event.get()
        self._human.handle_events(events)
        for event in events:
            if event.type == pygame.QUIT:
                self._running = False
            elif event.type == pygame.CONTROLLERDEVICEREMOVED:
                self._paused = True
                self.notify("Pad disconnected")
            elif event.type == pygame.KEYDOWN and event.key in self._hotkeys:
                self._hotkey(self._hotkeys[event.key])
        if not self._running:
            return
        action = self._human.read()
        flag = is_flag_pressed(action, self._play.pad)
        if flag and not self._flag_was_held and self._menu is None and self._waiting is None:
            self._open_menu(action)
        self._flag_was_held = flag

        if self._menu is not None and self._presses is not None:
            choice = self._menu.update(self._presses.update(action, time.monotonic()))
            if choice is not None:
                self._close_menu(choice)
        elif self._waiting is not None:
            active = is_human_active(action, self._play.pad)
            if active and self._released:
                self._waiting = None
            self._released |= not active
        if self._menu is None and self._waiting is None and not self._paused:
            self._step()
        self._draw()

    def _step(self) -> None:
        step = self._session.step()
        self.frames += 1
        if self._audio:
            self._audio.queue.push(self._env.get_audio())
        if step.done:
            self.notify("Game over, restarting")
            self._session.reset()

    def _draw(self) -> None:
        if self._menu is not None:
            self._window.show(self._menu.snapshot.frame, self._menu.lines)
            return
        lines = [self._message] if time.monotonic() < self._message_until else []
        if self._status:
            lines.append(self._status())
        if self._waiting is not None:
            lines.append(self._waiting)
        if self._paused:
            lines.append("PAUSED")
        self._window.show(self._session.frame, lines)

    def _open_menu(self, action) -> None:
        session = self._session
        if not session.snapshots:
            self.notify("Nothing to rewind to yet")
            return
        session.log(EventType.BAD_FLAG)
        rewind = self._play.rewind
        self._menu = RewindMenu(
            list(session.snapshots), session.frame_index, rewind.snapshot_every, self._fps, rewind
        )
        self._presses = Presses(action, rewind, time.monotonic())
        self._paused = False
        self._silence()

    def _close_menu(self, choice: Choice) -> None:
        self._menu = self._presses = None
        if choice.snapshot is None:
            self.notify("Cancelled")
            self.wait_for_player("Press anything to go on")
            return
        name = self._save_state("fix", choice.snapshot.state)
        self._session.rewind(choice.snapshot, choice.reason, name)
        self._on_rewind()
        self.notify(f"Rewound, saved {name}")
        self.wait_for_player("YOUR TURN: press anything to start")

    def _save_state(self, prefix: str, state: bytes | None = None) -> str:
        base = name = time.strftime(f"{prefix}-%Y%m%d-%H%M%S")
        number = 1
        while True:
            try:
                self._env.save_state_file(name, state)
                return name
            except FileExistsError:  # twice in one second
                number += 1
                name = f"{base}-{number}"

    def _silence(self) -> None:
        self.pacer.restart()
        if self._audio:
            self._audio.queue.clear()

    def _hotkey(self, name: str) -> None:
        session = self._session
        if name == "quit":
            self._running = False
        elif self._menu is not None:
            return  # finish or cancel the rewind first
        elif name == "pause":
            self._paused = not self._paused
            self._silence()
        elif name == "save_state":
            saved = self._save_state("save")
            session.log(EventType.SAVE_STATE, name=saved)
            self.notify(f"Saved {saved}")
        elif name == "mark_bad_episode":
            session.log(EventType.MARK_BAD_EPISODE)
            self.notify("Episode marked bad")
        elif name == "reset":
            session.reset()
            self.notify("Reset")
        elif name == "next_start" and self._on_next is not None:
            self._on_next()
