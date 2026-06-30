from __future__ import annotations

from dataclasses import dataclass

from project.application.ports.features import FeatureExtractor
from project.domain.audio.signal import AudioSignal
from project.domain.features.features import SpectralFeatures

@dataclass(frozen=True, slots=True)
class FeaturePair:
    custom: SpectralFeatures                                              
    library: SpectralFeatures                              

def extract_features(
    signal: AudioSignal,
    custom_extractor: FeatureExtractor,
    library_extractor: FeatureExtractor,
) -> FeaturePair:
                                                                                  
    return FeaturePair(
        custom=custom_extractor.extract(signal),
        library=library_extractor.extract(signal),
    )
