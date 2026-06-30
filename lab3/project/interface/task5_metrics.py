   

from __future__ import annotations

import argparse
import sys
from pathlib import Path

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Task 5 – Quality metrics comparison")
    p.add_argument("--noisy-dir", type=Path, default=Path("output/audio/noisy"))
    p.add_argument("--fig-out", type=Path, default=Path("output/figures/task5"))
    p.add_argument("--report-out", type=Path, default=Path("output/reports"))
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument(
        "--snr-values", type=float, nargs="+",
        default=[-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
    )
    return p

def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    from project.infrastructure.audio.repository import SoundfileAudioRepository
    from project.infrastructure.metrics.library_metrics import FullMetricsEvaluator
    from project.application.use_cases.evaluate_metrics import evaluate_metrics
    from project.interface.visualizer import plot_metrics_table, plot_metrics_curves

    noisy_dir: Path = args.noisy_dir
    if not noisy_dir.exists():
        print(f"[ERROR] Noisy audio directory not found: {noisy_dir}", file=sys.stderr)
        print("  Run task4_noise_mix.py first.", file=sys.stderr)
        return 1

    repo = SoundfileAudioRepository(target_sample_rate_hz=args.sample_rate)

                                                                             
    clean_files = sorted(noisy_dir.glob("*_clean.wav"))
    if not clean_files:
        print("[ERROR] No *_clean.wav found in noisy directory.", file=sys.stderr)
        return 1
    clean = repo.load(str(clean_files[0]))
    print(f"Clean reference: {clean_files[0].name}")

                                                                            
    degraded_pairs: list[tuple[str, object]] = []
    snr_axis: list[float] = []

    for snr in args.snr_values:
        pattern = f"*snr{snr:+.0f}dB.wav"
        matches = sorted(noisy_dir.glob(pattern))
        if not matches:
            print(f"  [WARN] No file matching {pattern} – skipping SNR={snr}dB")
            continue
        noisy = repo.load(str(matches[0]))
        label = f"SNR={snr:+.0f}dB"
        degraded_pairs.append((label, noisy))
        snr_axis.append(snr)
        print(f"  loaded {matches[0].name}")

    if not degraded_pairs:
        print("[ERROR] No noisy files found.", file=sys.stderr)
        return 1

                                                                             
    evaluator = FullMetricsEvaluator()
    report = evaluate_metrics(clean, degraded_pairs, evaluator)                          

                                                                             
    import pandas as pd
    df = pd.DataFrame(report.as_table())
    print("\n" + df.to_string(index=False))

                                                                             
    args.report_out.mkdir(parents=True, exist_ok=True)
    csv_path = args.report_out / "task5_metrics.csv"
    df.to_csv(str(csv_path), index=False)
    print(f"\nCSV saved to {csv_path}")

                                                                             
    args.fig_out.mkdir(parents=True, exist_ok=True)
    plot_metrics_table(
        report.rows,
        str(args.fig_out / "metrics_table.png"),
    )
    plot_metrics_curves(
        list(report.rows),
        snr_axis,
        str(args.fig_out / "metrics_curves.png"),
    )

    print("Task 5 complete.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
