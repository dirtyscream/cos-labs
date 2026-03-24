import numpy as np
from pathlib import Path


def normalize_for_audio(signal: np.ndarray, target_max: float = 0.9) -> np.ndarray:
    max_val = np.max(np.abs(signal))
    if max_val < 1e-10:
        return signal
    return signal * (target_max / max_val)


def save_wav(signal: np.ndarray, filepath: str | Path, sample_rate: int = 44100) -> Path:
    from scipy.io import wavfile
    normalized = normalize_for_audio(signal)
    int16_signal = np.clip(normalized * 32767, -32768, 32767).astype(np.int16)
    path = Path(filepath)
    wavfile.write(path, sample_rate, int16_signal)
    return path


def play(signal: np.ndarray, sample_rate: int = 44100, block: bool = True) -> None:
    import sounddevice as sd
    normalized = normalize_for_audio(signal)
    sd.play(normalized, samplerate=sample_rate, blocking=block)


def load_wav(filepath: str | Path) -> tuple[np.ndarray, int]:
    from scipy.io import wavfile
    sample_rate, int16_signal = wavfile.read(str(filepath))
    signal = int16_signal.astype(np.float64) / 32768.0
    return signal, sample_rate
