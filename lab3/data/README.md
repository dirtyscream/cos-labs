# Data directory

## Layout

```
data/
├── music/     ← 4 music files of different genres (e.g. Skrillex – Bangarang)
│              Accepted formats: .wav, .mp3, .flac, .ogg
├── voice/     ← Your voice recording(s) (mono, any length ≥ 5 s)
└── noise/     ← Optional noise file(s). If absent, white noise is generated.
```

## Tasks

| Task | Files used |
|------|-----------|
| Task 2 – Spectrograms     | `music/*`           |
| Task 3 – Spectral features | `music/*`          |
| Task 4 – Noise mixing     | `voice/*`, `noise/*` |
| Task 5 – Metrics          | `voice/*`, `noise/*` |
| Task 6 – DeepFilterNet2   | outputs of Task 4   |

## How to run

```bash
# from the lab3/ directory
python -m project.interface.task2_spectrogram
python -m project.interface.task3_features
python -m project.interface.task4_noise_mix
python -m project.interface.task5_metrics
python -m project.interface.task6_deepfilter
```
