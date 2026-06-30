from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True, slots=True)
class QualityMetrics:
       

    label: str                                                   

                                                  
    snr_db: float                                            
    sdr_db: float                                                 

                                    
    si_sdr_db: float                                       

                             
    pesq: Optional[float] = None                                 
    stoi: Optional[float] = None                                  
    nisqa: Optional[float] = None                                 
    dnsmos: Optional[float] = None                                

                                                           
    subjective: Optional[float] = None               

    def as_row(self) -> dict[str, object]:
        return {
            "Label": self.label,
            "SNR (dB)": round(self.snr_db, 2),
            "SDR (dB)": round(self.sdr_db, 2),
            "SI-SDR (dB)": round(self.si_sdr_db, 2),
            "PESQ": f"{self.pesq:.3f}" if self.pesq is not None else "N/A",
            "STOI": f"{self.stoi:.3f}" if self.stoi is not None else "N/A",
            "NISQA": f"{self.nisqa:.3f}" if self.nisqa is not None else "N/A",
            "DNSMOS": f"{self.dnsmos:.3f}" if self.dnsmos is not None else "N/A",
            "Subjective": f"{self.subjective:.1f}" if self.subjective is not None else "—",
        }
