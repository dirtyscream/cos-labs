   

from __future__ import annotations

import argparse
import sys
from pathlib import Path

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Task 2 – Mel-spectrogram comparison")
    p.add_argument("--data-dir", type=Path, default=Path("data/music"))
    p.add_argument("--output-dir", type=Path, default=Path("output/figures/task2"))
    p.add_argument("--sample-rate", type=int, default=22050)
    p.add_argument("--n-fft", type=int, default=2048)
    p.add_argument("--hop-length", type=int, default=512)
    p.add_argument("--n-mels", type=int, default=128)
    p.add_argument("--f-min", type=float, default=0.0)
    p.add_argument("--f-max", type=float, default=8000.0)
    p.add_argument("--max-files", type=int, default=4)
    return p

def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    from project.infrastructure.audio.repository import SoundfileAudioRepository
    from project.infrastructure.spectrogram.custom_mel import CustomMelSpectrogramComputer
    from project.infrastructure.spectrogram.librosa_impl import (
        LibrosaMelSpectrogramComputer,
        LibrosaSpectrogramComputer,
    )
    from project.application.use_cases.compute_spectrogram import compute_spectrograms
    from project.interface.visualizer import plot_mel_comparison

    repo = SoundfileAudioRepository(target_sample_rate_hz=args.sample_rate)
    custom_mel = CustomMelSpectrogramComputer(
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        f_min_hz=args.f_min,
        f_max_hz=args.f_max,
    )
    library_mel = LibrosaMelSpectrogramComputer(
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        f_min_hz=args.f_min,
        f_max_hz=args.f_max,
    )
    library_spec = LibrosaSpectrogramComputer(n_fft=args.n_fft, hop_length=args.hop_length)

    data_dir: Path = args.data_dir
    if not data_dir.exists():
        print(f"[ERROR] Data directory not found: {data_dir}", file=sys.stderr)
        print("  Put your music files in lab3/data/music/", file=sys.stderr)
        return 1

    audio_files = sorted(
        p for p in data_dir.iterdir()
        if p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}
    )[: args.max_files]

    if not audio_files:
        print(f"[ERROR] No audio files found in {data_dir}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Processing {len(audio_files)} file(s) from {data_dir} …")

    for audio_path in audio_files:
        print(f"  {audio_path.name}")
        signal = repo.load(str(audio_path))
        pair = compute_spectrograms(signal, custom_mel, library_mel, library_spec)

        out_path = str(args.output_dir / f"{signal.name}_mel_comparison.png")
        plot_mel_comparison(
            custom=pair.custom,
            library=pair.library,
            reference_spec=pair.spectrogram_library,
            signal_name=signal.name,
            output_path=out_path,
        )

    print("Task 2 complete.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
