from __future__ import annotations

from typing import Protocol

from project.domain.audio.signal import AudioSignal

class AudioRepository(Protocol):
    def load(self, path: str) -> AudioSignal: ...

    def save(self, path: str, signal: AudioSignal) -> None: ...
