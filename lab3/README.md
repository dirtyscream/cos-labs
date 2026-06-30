# Lab 3 – Audio Signal Processing

Clean Architecture + DDD implementation of audio signal processing tasks including
spectrogram analysis, spectral feature extraction, noise mixing, and quality evaluation.

## Variant

| Topic | Method |
|-------|--------|
| Spectrogram (custom) | **Mel-spectrogram** |
| Features (custom)    | **ZCR + Spectral Bandwidth** |
| Metrics (custom)     | **SNR + SDR** |
| Enhancement          | **DeepFilterNet2** |

---

## Project structure

```
lab3/
├── project/
│   ├── domain/              ← Entities and value objects (no deps)
│   │   ├── audio/signal.py          AudioSignal
│   │   ├── spectrogram/spectrogram.py  Spectrogram, MelSpectrogram
│   │   ├── features/features.py     SpectralFeatures
│   │   └── metrics/metrics.py       QualityMetrics
│   ├── application/         ← Use cases + port protocols
│   │   ├── ports/           Protocol interfaces (AudioRepository, etc.)
│   │   └── use_cases/       compute_spectrogram, extract_features,
│   │                        mix_noise, evaluate_metrics
│   ├── infrastructure/      ← Concrete adapters
│   │   ├── audio/repository.py      soundfile loader
│   │   ├── spectrogram/
│   │   │   ├── custom_mel.py        ← NumPy-only mel-spectrogram
│   │   │   └── librosa_impl.py      librosa mel + STFT
│   │   ├── features/
│   │   │   ├── custom_features.py   ← NumPy ZCR + bandwidth
│   │   │   └── librosa_features.py  all features via librosa
│   │   └── metrics/
│   │       ├── custom_metrics.py    ← SNR / SDR / SI-SDR
│   │       └── library_metrics.py   PESQ, STOI, NISQA, DNSMOS
│   └── interface/           ← Entry points
│       ├── visualizer.py
│       ├── task2_spectrogram.py
│       ├── task3_features.py
│       ├── task4_noise_mix.py
│       ├── task5_metrics.py
│       └── task6_deepfilter.py
├── data/
│   ├── music/   ← 4 music files (Skrillex – Bangarang, etc.)
│   ├── voice/   ← Your voice recording
│   └── noise/   ← Noise file (optional; white noise generated if absent)
├── output/
│   ├── figures/
│   ├── audio/
│   └── reports/
└── pyproject.toml
```

---

## Setup

```bash
cd lab3

# Using the shared venv (or create your own)
python -m venv .venv
source .venv/bin/activate

pip install numpy scipy librosa soundfile matplotlib pandas pesq pystoi tqdm

# Optional – for NISQA / DNSMOS / DeepFilterNet2:
pip install nisqa speechmos deepfilternet
```

---

## Running tasks

All tasks are run from the `lab3/` directory:

```bash
# Task 2 – mel-spectrogram (custom vs librosa)
python -m project.interface.task2_spectrogram

# Task 3 – spectral features (ZCR, bandwidth, centroid, rolloff, MFCC, chroma)
python -m project.interface.task3_features

# Task 4 – mix voice + noise at multiple SNR levels
python -m project.interface.task4_noise_mix

# Task 5 – quality metrics comparison table
python -m project.interface.task5_metrics

# Task 6 – DeepFilterNet2 enhancement + re-evaluate metrics  (requires deepfilternet)
python -m project.interface.task6_deepfilter
```

Each task accepts `--help` for all CLI options, e.g.:

```bash
python -m project.interface.task4_noise_mix --snr-values -10 0 10 20 --sample-rate 16000
```

---

## Custom implementations

### Mel-spectrogram (`infrastructure/spectrogram/custom_mel.py`)

Follows equations (40)–(46) from the lab manual:

1. **Framing** — Hann-windowed frames of length `n_fft`, step `hop_length`  
2. **FFT** — `np.fft.rfft` per frame → complex spectrum  
3. **Power spectrum** — `|X(k)|² / N` (periodogram)  
4. **Mel filterbank** — `n_mels` triangular filters equally spaced on the mel scale  
   (mel ↔ Hz: eqs. 43–44)  
5. **Apply filterbank** — matrix multiply: `M = H @ P`  (eq. 45)  
6. **Log compress** — `10·log₁₀(M)` in dB  (eq. 46)

### ZCR (`infrastructure/features/custom_features.py`)

```
ZCR[t] = 1/(2T) · Σ_{n=1}^{T} |sign(x[n]) − sign(x[n−1])|
```

### Spectral Bandwidth (`infrastructure/features/custom_features.py`)

```
SB[t] = sqrt( Σ_k (f_k − SC[t])² · |X[k,t]|²  /  Σ_k |X[k,t]|² )
```

### SNR / SDR / SI-SDR (`infrastructure/metrics/custom_metrics.py`)

```
SNR    = 10·log₁₀( ‖s‖² / ‖ŝ−s‖² )                             (eq. 48)
SDR    = 10·log₁₀( Σ|s[n]|² / Σ|ŝ[n]−s[n]|² )                 (eq. 51)
SI-SDR = 10·log₁₀( ‖s_target‖² / ‖ŝ−s_target‖² )               (eq. 52)
         where s_target = ⟨ŝ,s⟩/‖s‖² · s
```

---

## Output

| File | Description |
|------|-------------|
| `output/figures/task2/<name>_mel_comparison.png` | Custom vs librosa mel-spectrogram + STFT |
| `output/figures/task3/<name>_features.png`       | 6-panel feature overview per file |
| `output/figures/task4/<name>_noise_mix.png`      | Waveforms at each SNR level |
| `output/figures/task5/metrics_table.png`         | Quality metrics table |
| `output/figures/task5/metrics_curves.png`        | Metrics vs. input SNR |
| `output/figures/task6/enhanced_metrics_*.png`    | Enhanced metrics |
| `output/figures/task6/noisy_vs_enhanced.png`     | Before/after comparison |
| `output/reports/task5_metrics.csv`               | Metrics CSV for task 5 |
| `output/reports/task6_enhanced_metrics.csv`      | Metrics CSV for task 6 |
| `output/audio/noisy/*.wav`                       | Voice + noise at each SNR |
| `output/audio/enhanced/*.wav`                    | DeepFilterNet2 output |
