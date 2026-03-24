from __future__ import annotations

from dataclasses import dataclass

import matplotlib
import numpy as np

from project.application.ports.plotting import LabPlotsData, Plotter


@dataclass(frozen=True, slots=True)
class MatplotlibPlotter(Plotter):
    time_window_s: float = 0.05
    max_freq_hz: float = 6000.0

    def plot_lab(self, data: LabPlotsData, output_path: str | None, show: bool) -> None:
        if not show:
            matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        fs = float(data.original.sample_rate_hz)
        n_time = int(min(data.original.n_samples, max(16, round(self.time_window_s * fs))))
        t = data.original.time_axis_s()[:n_time]

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)

        ax0 = axes[0]
        ax0.plot(t, data.original.samples[:n_time], label="original")
        ax0.plot(t, data.noisy.samples[:n_time], label="noisy", alpha=0.8)
        ax0.plot(t, data.moving_average.samples[:n_time], label="moving average", alpha=0.9)
        ax0.plot(t, data.fir_bandpass.samples[:n_time], label="FIR band-pass", alpha=0.9)
        ax0.plot(t, data.iir_lowpass.samples[:n_time], label="IIR low-pass", alpha=0.9)
        ax0.set_title("Time-domain signals")
        ax0.set_xlabel("Time, s")
        ax0.set_ylabel("Amplitude")
        ax0.grid(True, alpha=0.25)
        ax0.legend(loc="upper right", ncols=2)

        ax1 = axes[1]
        for resp in data.responses:
            ax1.plot(resp.freq_hz, resp.magnitude_db, label=resp.name)
        ax1.set_title("Filter frequency responses (FFT of impulse response)")
        ax1.set_xlabel("Frequency, Hz")
        ax1.set_ylabel("Magnitude, dB")
        ax1.set_xlim(0.0, float(self.max_freq_hz))
        ax1.set_ylim(-120.0, 20.0)
        ax1.grid(True, alpha=0.25)
        ax1.legend(loc="lower right")

        if output_path is not None:
            fig.savefig(output_path, dpi=160)
        if show:
            plt.show()
        plt.close(fig)
