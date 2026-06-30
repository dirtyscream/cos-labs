   

from __future__ import annotations

import argparse
import sys
from pathlib import Path

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Task 6 – DeepFilterNet2 enhancement + metrics")
    p.add_argument("--noisy-dir", type=Path, default=Path("output/audio/noisy"))
    p.add_argument("--enhanced-dir", type=Path, default=Path("output/audio/enhanced"))
    p.add_argument("--fig-out", type=Path, default=Path("output/figures/task6"))
    p.add_argument("--report-out", type=Path, default=Path("output/reports"))
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument(
        "--snr-values", type=float, nargs="+",
        default=[-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
    )
    return p

def _enhance_with_deepfilter(
    input_path: str,
    output_path: str,
    sample_rate: int,
) -> None:
                                                         
    try:
        from df.enhance import enhance, init_df, load_audio, save_audio                        
    except ImportError:
        raise ImportError(
            "DeepFilterNet2 is not installed.\n"
            "Install it with:  pip install deepfilternet"
        )

    model, df_state, _ = init_df()
    audio, _ = load_audio(input_path, sr=df_state.sr())
    enhanced = enhance(model, df_state, audio)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    save_audio(output_path, enhanced, df_state.sr())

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

                                                                            
    try:
        import df              
    except ImportError:
        print(
            "[ERROR] deepfilternet not installed.\n"
            "  pip install deepfilternet",
            file=sys.stderr,
        )
        return 1

    args.enhanced_dir.mkdir(parents=True, exist_ok=True)
    args.fig_out.mkdir(parents=True, exist_ok=True)
    args.report_out.mkdir(parents=True, exist_ok=True)

    repo = SoundfileAudioRepository(target_sample_rate_hz=args.sample_rate)

                                                                             
    clean_files = sorted(noisy_dir.glob("*_clean.wav"))
    if not clean_files:
        print("[ERROR] No *_clean.wav found in noisy directory.", file=sys.stderr)
        return 1
    clean = repo.load(str(clean_files[0]))
    print(f"Clean reference: {clean_files[0].name}")

                                                                             
    enhanced_pairs: list[tuple[str, object]] = []
    snr_axis: list[float] = []

    for snr in args.snr_values:
        pattern = f"*snr{snr:+.0f}dB.wav"
        matches = sorted(noisy_dir.glob(pattern))
        if not matches:
            print(f"  [WARN] No file matching {pattern} – skipping SNR={snr}dB")
            continue

        noisy_path = str(matches[0])
        stem = matches[0].stem
        enhanced_path = str(args.enhanced_dir / f"{stem}_enhanced.wav")

        print(f"  Enhancing {matches[0].name} …")
        _enhance_with_deepfilter(noisy_path, enhanced_path, args.sample_rate)

        enhanced = repo.load(enhanced_path)
        label = f"enhanced SNR={snr:+.0f}dB"
        enhanced_pairs.append((label, enhanced))
        snr_axis.append(snr)

    if not enhanced_pairs:
        print("[ERROR] No files were enhanced.", file=sys.stderr)
        return 1

                                                                             
    evaluator = FullMetricsEvaluator()
    report = evaluate_metrics(clean, enhanced_pairs, evaluator)                          

    import pandas as pd
    df_out = pd.DataFrame(report.as_table())
    print("\n" + df_out.to_string(index=False))

    csv_path = args.report_out / "task6_enhanced_metrics.csv"
    df_out.to_csv(str(csv_path), index=False)
    print(f"\nCSV saved to {csv_path}")

    plot_metrics_table(
        report.rows,
        str(args.fig_out / "enhanced_metrics_table.png"),
    )
    plot_metrics_curves(
        list(report.rows),
        snr_axis,
        str(args.fig_out / "enhanced_metrics_curves.png"),
    )

                                                                            
    _plot_comparison(
        noisy_csv=args.report_out / "task5_metrics.csv",
        enhanced_csv=csv_path,
        out_path=args.fig_out / "noisy_vs_enhanced.png",
    )

    print("Task 6 complete.")
    return 0

def _plot_comparison(
    noisy_csv: Path,
    enhanced_csv: Path,
    out_path: Path,
) -> None:
                                                                           
    import pandas as pd
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")

    if not noisy_csv.exists() or not enhanced_csv.exists():
        print("  [WARN] Cannot plot comparison: CSV files missing.")
        return

    df_noisy = pd.read_csv(noisy_csv)
    df_enhanced = pd.read_csv(enhanced_csv)

    numeric_cols = ["SNR (dB)", "SDR (dB)", "SI-SDR (dB)", "PESQ", "STOI", "NISQA", "DNSMOS"]
    available = [c for c in numeric_cols if c in df_noisy.columns and c in df_enhanced.columns]
    if not available:
        return

    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 4))
    if n == 1:
        axes = [axes]                            
    fig.suptitle("Noisy vs. DeepFilterNet2 Enhanced (mean across SNR levels)", fontsize=11)

    for ax, col in zip(axes, available):
        def _mean(df: pd.DataFrame, c: str) -> float:
            try:
                return float(pd.to_numeric(df[c], errors="coerce").mean())
            except Exception:
                return 0.0

        vals = [_mean(df_noisy, col), _mean(df_enhanced, col)]
        colors = ["steelblue", "tomato"]
        ax.bar(["Noisy", "Enhanced"], vals, color=colors, width=0.5)
        ax.set_title(col, fontsize=9)
        ax.set_ylabel(col)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → saved {out_path}")

if __name__ == "__main__":
    raise SystemExit(main())
