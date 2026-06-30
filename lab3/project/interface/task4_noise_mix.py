   

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Task 4 – Noise mixing")
    p.add_argument("--voice-dir", type=Path, default=Path("data/voice"))
    p.add_argument("--noise-dir", type=Path, default=Path("data/noise"))
    p.add_argument("--audio-out", type=Path, default=Path("output/audio/noisy"))
    p.add_argument("--fig-out", type=Path, default=Path("output/figures/task4"))
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument(
        "--snr-values", type=float, nargs="+",
        default=[-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
        help="SNR levels in dB to generate",
    )
    p.add_argument("--seed", type=int, default=42)
    return p

def _load_or_generate_noise(
    noise_dir: Path,
    clean_length: int,
    sample_rate: int,
    seed: int,
) -> "AudioSignal":                              
    from project.infrastructure.audio.repository import SoundfileAudioRepository
    from project.domain.audio.signal import AudioSignal

    audio_files = sorted(
        p for p in noise_dir.iterdir()
        if p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}
    ) if noise_dir.exists() else []

    if audio_files:
        repo = SoundfileAudioRepository(target_sample_rate_hz=sample_rate)
        return repo.load(str(audio_files[0]))

                              
    print("  [INFO] No noise file found – generating white noise.")
    rng = np.random.default_rng(seed)
    samples = rng.standard_normal(clean_length).astype(np.float64)
    return AudioSignal(samples=samples, sample_rate_hz=sample_rate, name="white_noise")

def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    from project.infrastructure.audio.repository import SoundfileAudioRepository
    from project.application.use_cases.mix_noise import NoiseMixConfig, mix_noise
    from project.interface.visualizer import plot_noise_mix

    repo = SoundfileAudioRepository(target_sample_rate_hz=args.sample_rate)

                                                                             
    if not args.voice_dir.exists():
        print(f"[ERROR] Voice directory not found: {args.voice_dir}", file=sys.stderr)
        return 1

    voice_files = sorted(
        p for p in args.voice_dir.iterdir()
        if p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}
    )
    if not voice_files:
        print(f"[ERROR] No audio files found in {args.voice_dir}", file=sys.stderr)
        return 1

    print(f"Loading voice: {voice_files[0].name}")
    clean = repo.load(str(voice_files[0]))

                                                                             
    noise = _load_or_generate_noise(
        args.noise_dir, clean.n_samples, args.sample_rate, args.seed
    )
    print(f"Noise source: {noise.name}")

                                                                             
    cfg = NoiseMixConfig(snr_values_db=tuple(args.snr_values), seed=args.seed)
    result = mix_noise(clean, noise, cfg)

                                                                             
    args.audio_out.mkdir(parents=True, exist_ok=True)
    for snr, noisy in zip(result.snr_values_db, result.noisy_signals):
        fname = f"{clean.name}_snr{snr:+.0f}dB.wav"
        out_path = str(args.audio_out / fname)
        repo.save(out_path, noisy)
        print(f"  saved {out_path}")

                                   
    repo.save(str(args.audio_out / f"{clean.name}_clean.wav"), clean)

                                                                            
    args.fig_out.mkdir(parents=True, exist_ok=True)
    fig_path = str(args.fig_out / f"{clean.name}_noise_mix.png")
    noisy_pairs = list(zip(result.snr_values_db, result.noisy_signals))
    plot_noise_mix(clean, noisy_pairs, fig_path)

    print("Task 4 complete.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
