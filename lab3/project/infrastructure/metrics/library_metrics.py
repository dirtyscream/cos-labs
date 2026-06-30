   

from __future__ import annotations

import tempfile
import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from project.domain.audio.signal import AudioSignal
from project.domain.metrics.metrics import QualityMetrics
from project.infrastructure.metrics.custom_metrics import (
    CustomMetricsEvaluator,
    sdr_db,
    si_sdr_db,
    snr_db,
)

                                                                             
                         
                                                                             

@lru_cache(maxsize=None)
def _have_pesq() -> bool:
    try:
        import pesq              
        return True
    except ImportError:
        warnings.warn("pesq not installed – PESQ metric unavailable.  pip install pesq")
        return False

@lru_cache(maxsize=None)
def _have_stoi() -> bool:
    try:
        import pystoi              
        return True
    except ImportError:
        warnings.warn("pystoi not installed – STOI metric unavailable.  pip install pystoi")
        return False

@lru_cache(maxsize=None)
def _have_nisqa() -> bool:
    try:
        from nisqa.NISQA_model import nisqaModel as _  # noqa: F401
        return True
    except (ImportError, ModuleNotFoundError):
        warnings.warn("nisqa not installed – NISQA metric unavailable.  pip install nisqa")
        return False

@lru_cache(maxsize=None)
def _have_speechmos() -> bool:
    try:
        from speechmos import dnsmos as _dnsmos_mod  # noqa: F401
        return True
    except ImportError:
        warnings.warn(
            "speechmos not installed – DNSMOS metric unavailable.  pip install speechmos"
        )
        return False

                                                                             
                        
                                                                             

def _compute_pesq(clean: np.ndarray, degraded: np.ndarray, sr: int) -> float | None:
    if not _have_pesq():
        return None
    from pesq import pesq, PesqError                        

                                                                       
    if sr not in (8000, 16000):
        import librosa
        target_sr = 16000
        clean = librosa.resample(clean, orig_sr=sr, target_sr=target_sr)
        degraded = librosa.resample(degraded, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    mode = "wb" if sr == 16000 else "nb"
    try:
        return float(pesq(sr, clean, degraded, mode))
    except PesqError as exc:
        warnings.warn(f"PESQ computation failed: {exc}")
        return None

def _compute_stoi(clean: np.ndarray, degraded: np.ndarray, sr: int) -> float | None:
    if not _have_stoi():
        return None
    from pystoi import stoi                        

    try:
        return float(stoi(clean, degraded, sr, extended=False))
    except Exception as exc:
        warnings.warn(f"STOI computation failed: {exc}")
        return None

def _compute_nisqa(degraded: AudioSignal) -> float | None:
                                                                     
    if not _have_nisqa():
        return None
    try:
        import os
        import tempfile
        import soundfile as sf
        from nisqa.NISQA_model import nisqaModel

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        sf.write(tmp_path, degraded.samples, degraded.sample_rate_hz, subtype="PCM_16")

        args = {
            "mode": "predict_file",
            "pretrained_model": "nisqa_pretrained",
            "deg": tmp_path,
            "output_dir": None,
            "ms_channel": None,
            "dim": False,
            "double_ended": False,
            "ms_sr": 48000,
            "ms_fmax": 16000,
            "ms_n_fft": 1024,
            "ms_hop_length": 80,
            "ms_win_length": 170,
            "ms_n_mels": 32,
            "ms_seg_length": 15,
            "ms_seg_hop_length": 1,
            "ms_max_segments": None,
            "tr_bs_val": 1,
            "tr_num_workers": 0,
            "tr_parallel": False,
        }
        model = nisqaModel(args)
        df = model.predict()
        os.unlink(tmp_path)

        return float(df["mos_pred"].iloc[0])
    except Exception as exc:
        warnings.warn(f"NISQA computation failed: {exc}")
        return None

def _compute_dnsmos(degraded: AudioSignal) -> float | None:
                                                                      
    if not _have_speechmos():
        return None
    try:
        from speechmos.dnsmos import run as dnsmos_run
        import librosa

        _DNSMOS_SR = 16000
        samples = degraded.samples
        if degraded.sample_rate_hz != _DNSMOS_SR:
            samples = librosa.resample(
                samples, orig_sr=degraded.sample_rate_hz, target_sr=_DNSMOS_SR
            )

        result = dnsmos_run(samples.astype("float32"), sr=_DNSMOS_SR)
        if isinstance(result, dict):
            return float(result.get("ovrl_mos", result.get("p808_mos", list(result.values())[0])))
        return float(result)
    except Exception as exc:
        warnings.warn(f"DNSMOS computation failed: {exc}")
        return None

                                                                             
                                    
                                                                             

@dataclass(frozen=True, slots=True)
class FullMetricsEvaluator:
       

    def evaluate(
        self, clean: AudioSignal, degraded: AudioSignal, label: str
    ) -> QualityMetrics:
        if clean.sample_rate_hz != degraded.sample_rate_hz:
            raise ValueError(
                f"Sample-rate mismatch: clean={clean.sample_rate_hz} "
                f"vs degraded={degraded.sample_rate_hz}"
            )
        n = min(clean.n_samples, degraded.n_samples)
        s = clean.samples[:n]
        s_hat = degraded.samples[:n]

        pesq_score = _compute_pesq(s, s_hat, clean.sample_rate_hz)
        stoi_score = _compute_stoi(s, s_hat, clean.sample_rate_hz)

        degraded_trimmed = degraded.with_samples(s_hat)
        nisqa_score = _compute_nisqa(degraded_trimmed)
        dnsmos_score = _compute_dnsmos(degraded_trimmed)

        return QualityMetrics(
            label=label,
            snr_db=snr_db(s, s_hat),
            sdr_db=sdr_db(s, s_hat),
            si_sdr_db=si_sdr_db(s, s_hat),
            pesq=pesq_score,
            stoi=stoi_score,
            nisqa=nisqa_score,
            dnsmos=dnsmos_score,
        )
