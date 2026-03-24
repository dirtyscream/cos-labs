from __future__ import annotations

import wave
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from project.application.ports.audio import AudioRepository
from project.domain.signal.signal import Signal


Int16Array = NDArray[np.int16]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class WavAudioRepository(AudioRepository):
    def load_wav_mono(self, path: str) -> Signal:
        with wave.open(path, "rb") as wf:
            n_channels = int(wf.getnchannels())
            sample_rate_hz = int(wf.getframerate())
            sampwidth = int(wf.getsampwidth())
            n_frames = int(wf.getnframes())
            raw = wf.readframes(n_frames)

        if sampwidth != 2:
            raise ValueError("Only 16-bit PCM WAV is supported")

        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64, copy=False)
        if n_channels <= 0:
            raise ValueError("Invalid channel count")
        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=1).astype(np.float64, copy=False)
        x = (data / 32768.0).astype(np.float64, copy=False)
        return Signal(samples=x, sample_rate_hz=sample_rate_hz)

    def save_wav_mono(self, path: str, signal: Signal) -> None:
        x = np.asarray(signal.samples, dtype=np.float64)
        x = np.clip(x, -1.0, 1.0)
        pcm: Int16Array = (np.round(x * 32767.0)).astype(np.int16, copy=False)

        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(signal.sample_rate_hz))
            wf.writeframes(pcm.tobytes())

