   

from __future__ import annotations

import argparse
import sys
from pathlib import Path

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Task 3 – Spectral features")
    p.add_argument("--data-dir", type=Path, default=Path("data/music"))
    p.add_argument("--output-dir", type=Path, default=Path("output/figures/task3"))
    p.add_argument("--sample-rate", type=int, default=22050)
    p.add_argument("--n-fft", type=int, default=2048)
    p.add_argument("--hop-length", type=int, default=512)
    p.add_argument("--n-mfcc", type=int, default=13)
    p.add_argument("--max-files", type=int, default=4)
    return p

def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    from project.infrastructure.audio.repository import SoundfileAudioRepository
    from project.infrastructure.features.custom_features import CustomFeatureExtractor
    from project.infrastructure.features.librosa_features import LibrosaFeatureExtractor
    from project.application.use_cases.extract_features import extract_features
    from project.interface.visualizer import plot_features

    repo = SoundfileAudioRepository(target_sample_rate_hz=args.sample_rate)
    custom_extractor = CustomFeatureExtractor(
        n_fft=args.n_fft, hop_length=args.hop_length, n_mfcc=args.n_mfcc
    )
    library_extractor = LibrosaFeatureExtractor(
        n_fft=args.n_fft, hop_length=args.hop_length, n_mfcc=args.n_mfcc
    )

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
        pair = extract_features(signal, custom_extractor, library_extractor)

        out_path = str(args.output_dir / f"{signal.name}_features.png")
        plot_features(
            signal=signal,
            custom_feat=pair.custom,
            library_feat=pair.library,
            signal_name=signal.name,
            output_path=out_path,
        )

        _print_feature_summary(signal.name, pair.library)

    print("Task 3 complete.")
    return 0

def _print_feature_summary(name: str, feat: object) -> None:
    import numpy as np
    from project.domain.features.features import SpectralFeatures

    f: SpectralFeatures = feat                            
    print(f"    ZCR      mean={np.mean(f.zcr):.4f}  std={np.std(f.zcr):.4f}")
    print(f"    Bandwidth mean={np.mean(f.bandwidth)/1e3:.2f} kHz  std={np.std(f.bandwidth)/1e3:.2f} kHz")
    print(f"    Centroid  mean={np.mean(f.centroid)/1e3:.2f} kHz")
    print(f"    Rolloff   mean={np.mean(f.rolloff)/1e3:.2f} kHz")

if __name__ == "__main__":
    raise SystemExit(main())
