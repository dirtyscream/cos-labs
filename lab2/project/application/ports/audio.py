from __future__ import annotations

from typing import Protocol

from project.domain.signal.signal import Signal


class AudioRepository(Protocol):
    def load_wav_mono(self, path: str) -> Signal: ...

    def save_wav_mono(self, path: str, signal: Signal) -> None: ...

