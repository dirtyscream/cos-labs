from __future__ import annotations

from dataclasses import dataclass

from project.application.ports.spectrogram import MelSpectrogramComputer, SpectrogramComputer
from project.domain.audio.signal import AudioSignal
from project.domain.spectrogram.spectrogram import MelSpectrogram, Spectrogram

@dataclass(frozen=True, slots=True)
class SpectrogramPair:
    custom: MelSpectrogram
    library: MelSpectrogram
    spectrogram_library: Spectrogram                                                   

def compute_spectrograms(
    signal: AudioSignal,
    custom_mel: MelSpectrogramComputer,
    library_mel: MelSpectrogramComputer,
    library_spec: SpectrogramComputer,
) -> SpectrogramPair:
                                                                                   
    return SpectrogramPair(
        custom=custom_mel.compute(signal),
        library=library_mel.compute(signal),
        spectrogram_library=library_spec.compute(signal),
    )
