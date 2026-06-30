from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

@dataclass(frozen=True, slots=True)
class SpectralFeatures:                                 
    zcr: FloatArray                                                 
    bandwidth: FloatArray                                            
                                                   
    centroid: FloatArray                                             
    rolloff: FloatArray                                              
    mfcc: FloatArray                                              
    chroma: FloatArray                                            

    time_s: FloatArray                                               
    source: str = ""

    def __post_init__(self) -> None:
        for attr in ("zcr", "bandwidth", "centroid", "rolloff", "mfcc", "chroma", "time_s"):
            object.__setattr__(self, attr, np.asarray(getattr(self, attr), dtype=np.float64).copy())
