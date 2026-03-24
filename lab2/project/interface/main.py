from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

from project.application.ports.audio import AudioRepository
from project.application.ports.plotting import Plotter
from project.application.use_cases.add_noise import NoiseConfig
from project.application.use_cases.generate_signal import generate_c4_sine
from project.application.use_cases.run_lab import LabConfig, run_lab
from project.infrastructure.audio.wav_repository import WavAudioRepository
from project.infrastructure.plotting.matplotlib_plotter import MatplotlibPlotter


@dataclass(frozen=True, slots=True)
class CliConfig:
    input_wav: str | None
    duration_s: float
    sample_rate_hz: int
    seed: int
    output_dir: str
    show_plots: bool


def _parse_args(argv: list[str] | None = None) -> CliConfig:
    p = argparse.ArgumentParser(prog="lab2", description="Digital Filter Design laboratory work")
    p.add_argument("--input-wav", type=str, default=None)
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--sample-rate", type=int, default=44100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", type=str, default="output")
    p.add_argument("--show-plots", action="store_true")
    a = p.parse_args(argv)
    return CliConfig(
        input_wav=a.input_wav,
        duration_s=float(a.duration),
        sample_rate_hz=int(a.sample_rate),
        seed=int(a.seed),
        output_dir=str(a.output_dir),
        show_plots=bool(a.show_plots),
    )


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _run(
    cfg: CliConfig,
    audio: AudioRepository,
    plotter: Plotter,
) -> int:
    _ensure_dir(cfg.output_dir)

    if cfg.input_wav is None:
        original = generate_c4_sine(duration_s=cfg.duration_s, sample_rate_hz=cfg.sample_rate_hz)
    else:
        original = audio.load_wav_mono(cfg.input_wav)

    lab_cfg = LabConfig(noise=NoiseConfig(seed=cfg.seed))
    result = run_lab(original, lab_cfg)

    audio.save_wav_mono(os.path.join(cfg.output_dir, "noisy.wav"), result.data.noisy)
    audio.save_wav_mono(os.path.join(cfg.output_dir, "moving_average.wav"), result.data.moving_average)
    audio.save_wav_mono(os.path.join(cfg.output_dir, "fir_bandpass.wav"), result.data.fir_bandpass)
    audio.save_wav_mono(os.path.join(cfg.output_dir, "iir_lowpass.wav"), result.data.iir_lowpass)

    plot_path = os.path.join(cfg.output_dir, "lab_plots.png")
    plotter.plot_lab(result.data, output_path=plot_path, show=cfg.show_plots)
    return 0


def main(argv: list[str] | None = None) -> int:
    cfg = _parse_args(argv)
    audio = WavAudioRepository()
    plotter = MatplotlibPlotter()
    return _run(cfg, audio, plotter)


if __name__ == "__main__":
    raise SystemExit(main())
