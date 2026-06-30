from __future__ import annotations

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from project.domain.audio.signal import AudioSignal
from project.domain.features.features import SpectralFeatures
from project.domain.metrics.metrics import QualityMetrics
from project.domain.spectrogram.spectrogram import MelSpectrogram, Spectrogram

matplotlib.use("Agg")                                                

                                                                             
         
                                                                             

def _save(fig: plt.Figure, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → saved {path}")

def _mel_img(ax: plt.Axes, mel: MelSpectrogram, title: str) -> None:
    im = ax.imshow(
        mel.mel_db,
        origin="lower",
        aspect="auto",
        extent=[mel.time_s[0], mel.time_s[-1], mel.mel_freq_hz[0], mel.mel_freq_hz[-1]],
        cmap="magma",
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    plt.colorbar(im, ax=ax, label="dB")

def _spec_img(ax: plt.Axes, spec: Spectrogram, title: str) -> None:
    im = ax.imshow(
        spec.power_db,
        origin="lower",
        aspect="auto",
        extent=[spec.time_s[0], spec.time_s[-1], spec.freq_hz[0], spec.freq_hz[-1]],
        cmap="magma",
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    plt.colorbar(im, ax=ax, label="dB")

                                                                             
                       
                                                                             

def plot_mel_comparison(
    custom: MelSpectrogram,
    library: MelSpectrogram,
    reference_spec: Spectrogram,
    signal_name: str,
    output_path: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Spectrograms — {signal_name}", fontsize=12)
    _mel_img(axes[0], custom, f"Mel-spectrogram (custom, {custom.n_mels} bands)")
    _mel_img(axes[1], library, f"Mel-spectrogram (librosa, {library.n_mels} bands)")
    _spec_img(axes[2], reference_spec, "Power Spectrogram (librosa)")
    fig.tight_layout()
    _save(fig, output_path)

                                                                             
                            
                                                                             

def plot_features(
    signal: AudioSignal,
    custom_feat: SpectralFeatures,
    library_feat: SpectralFeatures,
    signal_name: str,
    output_path: str,
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    fig.suptitle(f"Spectral Features — {signal_name}", fontsize=13)

                             
    ax = axes[0, 0]
    ax.plot(library_feat.time_s, library_feat.zcr, color="steelblue", lw=0.8, label="librosa")
    ax.plot(custom_feat.time_s, custom_feat.zcr, color="tomato", lw=0.8, ls="--", label="custom")
    ax.set_title("Zero-Crossing Rate (ZCR)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("ZCR")
    ax.legend(fontsize=8)

                                            
    ax = axes[0, 1]
    ax.plot(library_feat.time_s, library_feat.bandwidth / 1e3, color="steelblue", lw=0.8, label="librosa")
    ax.plot(custom_feat.time_s, custom_feat.bandwidth / 1e3, color="tomato", lw=0.8, ls="--", label="custom")
    ax.set_title("Spectral Bandwidth")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Bandwidth (kHz)")
    ax.legend(fontsize=8)

                                 
    ax = axes[1, 0]
    ax.plot(library_feat.time_s, library_feat.centroid / 1e3, color="mediumseagreen", lw=0.8)
    ax.set_title("Spectral Centroid (librosa)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (kHz)")

                                
    ax = axes[1, 1]
    ax.plot(library_feat.time_s, library_feat.rolloff / 1e3, color="mediumpurple", lw=0.8)
    ax.set_title("Spectral Rolloff 85% (librosa)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (kHz)")

                            
    ax = axes[2, 0]
    img = ax.imshow(
        library_feat.mfcc,
        origin="lower",
        aspect="auto",
        extent=[library_feat.time_s[0], library_feat.time_s[-1], 0, library_feat.mfcc.shape[0]],
        cmap="coolwarm",
        interpolation="nearest",
    )
    plt.colorbar(img, ax=ax)
    ax.set_title(f"MFCC ({library_feat.mfcc.shape[0]} coefficients, librosa)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MFCC index")

                              
    ax = axes[2, 1]
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    img2 = ax.imshow(
        library_feat.chroma,
        origin="lower",
        aspect="auto",
        extent=[library_feat.time_s[0], library_feat.time_s[-1], 0, 12],
        cmap="YlOrRd",
        interpolation="nearest",
        vmin=0.0,
        vmax=1.0,
    )
    plt.colorbar(img2, ax=ax)
    ax.set_yticks(np.arange(12) + 0.5)
    ax.set_yticklabels(note_names, fontsize=7)
    ax.set_title("Chroma (librosa)")
    ax.set_xlabel("Time (s)")

    fig.tight_layout()
    _save(fig, output_path)

                                                                             
                       
                                                                             

def plot_noise_mix(
    clean: AudioSignal,
    noisy_signals: list[tuple[float, AudioSignal]],
    output_path: str,
) -> None:
    n_noisy = len(noisy_signals)
    fig, axes = plt.subplots(n_noisy + 1, 1, figsize=(14, 2.5 * (n_noisy + 1)), sharex=True)
    fig.suptitle("Voice + Noise mixing at different SNR levels", fontsize=12)

    def _plot_wave(ax: plt.Axes, sig: AudioSignal, title: str) -> None:
        t = sig.time_axis_s()
        ax.plot(t, sig.samples, lw=0.4, color="steelblue")
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("Amplitude")
        ax.set_ylim(-1.05, 1.05)

    _plot_wave(axes[0], clean.normalized(), "Clean voice")
    for i, (snr, noisy) in enumerate(noisy_signals):
        _plot_wave(axes[i + 1], noisy.normalized(), f"SNR = {snr:+.0f} dB")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    _save(fig, output_path)

                                                                             
                                   
                                                                             

def plot_metrics_table(
    metrics: list[QualityMetrics],
    output_path: str,
) -> None:
    import pandas as pd

    rows = [m.as_row() for m in metrics]
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(
        figsize=(max(10, len(df.columns) * 1.4), max(3, len(df) * 0.5 + 1))
    )
    ax.axis("off")
    tbl = ax.table(
        cellText=df.values,
        colLabels=df.columns.tolist(),
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.auto_set_column_width(list(range(len(df.columns))))
    for j in range(len(df.columns)):
        tbl[0, j].set_facecolor("#4472C4")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    fig.suptitle("Audio Quality Metrics Comparison", fontsize=12, y=0.98)
    fig.tight_layout()
    _save(fig, output_path)

def plot_metrics_curves(
    metrics: list[QualityMetrics],
    snr_axis: list[float],
    output_path: str,
) -> None:
    metric_names = ["snr_db", "sdr_db", "si_sdr_db", "pesq", "stoi", "nisqa", "dnsmos"]
    labels = ["SNR (dB)", "SDR (dB)", "SI-SDR (dB)", "PESQ", "STOI", "NISQA", "DNSMOS"]
    colors = ["steelblue", "tomato", "mediumseagreen", "mediumpurple", "darkorange", "teal", "crimson"]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle("Metrics vs. Input SNR", fontsize=12)
    axes_flat = axes.flatten()

    for i, (name, lbl, col) in enumerate(zip(metric_names, labels, colors)):
        ax = axes_flat[i]
        values = [getattr(m, name) for m in metrics]
        valid = [(x, v) for x, v in zip(snr_axis, values) if v is not None]
        if valid:
            xs, ys = zip(*valid)
            ax.plot(xs, ys, marker="o", color=col, lw=1.5)
        ax.set_title(lbl)
        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel(lbl)
        ax.grid(True, lw=0.4)

    axes_flat[-1].set_visible(False)
    fig.tight_layout()
    _save(fig, output_path)
