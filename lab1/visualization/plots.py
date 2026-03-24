import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from transforms.dft import DiscreteFourierTransform
from operations.convolution import ConvolutionOperator
from operations.correlation import CorrelationOperator


class PlotGenerator:

    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.plot_count = 0

    def plot_time_domain_overview(
        self,
        time_array: np.ndarray,
        first_signal: np.ndarray,
        second_signal: np.ndarray,
        first_label: str = 'x(t)',
        second_label: str = 'y(t)',
        step: int = 10
    ) -> None:
        plt.figure(figsize=(12, 5))
        plt.plot(time_array[::step], first_signal[::step],
                 label=first_label, linewidth=1.5)
        plt.plot(time_array[::step], second_signal[::step],
                 label=second_label, alpha=0.8, linewidth=1.5)
        plt.xlabel('Time, s', fontsize=12)
        plt.ylabel('Amplitude', fontsize=12)
        plt.title('Time Domain Signals - Overview',
                  fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        self.plot_count += 1

    def plot_time_domain_zoom(
        self,
        time_array: np.ndarray,
        first_signal: np.ndarray,
        second_signal: np.ndarray,
        first_label: str = 'x(t)',
        second_label: str = 'y(t)',
        max_time: float = 0.01
    ) -> None:
        mask = time_array <= max_time
        plt.figure(figsize=(12, 5))
        plt.plot(time_array[mask], first_signal[mask],
                 label=first_label, linewidth=2)
        plt.plot(time_array[mask], second_signal[mask],
                 label=second_label, alpha=0.8, linewidth=2)
        plt.xlabel('Time, s', fontsize=12)
        plt.ylabel('Amplitude', fontsize=12)
        plt.title(
            f'Time Domain Signals - Zoom (0 to {max_time} s)', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        self.plot_count += 1

    def plot_amplitude_spectrum(
        self,
        signal: np.ndarray,
        title_prefix: str = '',
        use_manual_dft: bool = False
    ) -> None:
        signal_array = np.asarray(signal, dtype=float)
        signal_length = len(signal_array)

        if use_manual_dft:
            frequency_domain = DiscreteFourierTransform.forward(signal_array)
        else:
            frequency_domain = np.fft.fft(signal_array)

        frequencies = np.fft.fftfreq(signal_length, d=1.0 / self.sample_rate)
        positive_freq_mask = frequencies >= 0

        amplitude = np.abs(frequency_domain)

        plt.figure(figsize=(12, 5))
        plt.plot(frequencies[positive_freq_mask],
                 amplitude[positive_freq_mask], linewidth=1.5)
        plt.xlabel('Frequency, Hz', fontsize=12)
        plt.ylabel('|X(f)|', fontsize=12)
        plt.title(f'{title_prefix} Amplitude Spectrum',
                  fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        self.plot_count += 1

    def plot_phase_spectrum(
        self,
        signal: np.ndarray,
        title_prefix: str = '',
        use_manual_dft: bool = False
    ) -> None:
        signal_array = np.asarray(signal, dtype=float)
        signal_length = len(signal_array)

        if use_manual_dft:
            frequency_domain = DiscreteFourierTransform.forward(signal_array)
        else:
            frequency_domain = np.fft.fft(signal_array)

        frequencies = np.fft.fftfreq(signal_length, d=1.0 / self.sample_rate)
        positive_freq_mask = frequencies >= 0

        phase = np.angle(frequency_domain)

        plt.figure(figsize=(12, 5))
        plt.plot(frequencies[positive_freq_mask],
                 phase[positive_freq_mask], linewidth=1.5)
        plt.xlabel('Frequency, Hz', fontsize=12)
        plt.ylabel('Phase, rad', fontsize=12)
        plt.title(f'{title_prefix} Phase Spectrum',
                  fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        self.plot_count += 1

    def plot_amplitude_and_phase_spectrum(
        self,
        signal: np.ndarray,
        title_prefix: str = '',
        use_manual_dft: bool = False
    ) -> None:
        signal_array = np.asarray(signal, dtype=float)
        signal_length = len(signal_array)

        if use_manual_dft:
            frequency_domain = DiscreteFourierTransform.forward(signal_array)
        else:
            frequency_domain = np.fft.fft(signal_array)

        frequencies = np.fft.fftfreq(signal_length, d=1.0 / self.sample_rate)
        positive_freq_mask = frequencies >= 0

        amplitude = np.abs(frequency_domain)
        phase = np.angle(frequency_domain)

        plt.figure(figsize=(12, 8))

        plt.subplot(2, 1, 1)
        plt.plot(frequencies[positive_freq_mask],
                 amplitude[positive_freq_mask], linewidth=1.5)
        plt.xlabel('Frequency, Hz', fontsize=12)
        plt.ylabel('|X(f)|', fontsize=12)
        plt.title(f'{title_prefix} Amplitude Spectrum',
                  fontsize=13, fontweight='bold')
        plt.grid(True, alpha=0.3)

        plt.subplot(2, 1, 2)
        plt.plot(frequencies[positive_freq_mask],
                 phase[positive_freq_mask], linewidth=1.5)
        plt.xlabel('Frequency, Hz', fontsize=12)
        plt.ylabel('Phase, rad', fontsize=12)
        plt.title(f'{title_prefix} Phase Spectrum',
                  fontsize=13, fontweight='bold')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        self.plot_count += 1

    def plot_convolution_comparison(
        self,
        first_signal: np.ndarray,
        second_signal: np.ndarray
    ) -> Tuple[float, float]:
        conv_manual = ConvolutionOperator.linear_manual(
            first_signal, second_signal)
        conv_lib = ConvolutionOperator.linear_library(
            first_signal, second_signal)
        conv_fft = ConvolutionOperator.fast_via_fft(
            first_signal, second_signal)

        error_manual_lib = np.max(np.abs(conv_manual - conv_lib))
        error_manual_fft = np.max(np.abs(conv_manual - conv_fft))

        plt.figure(figsize=(12, 6))
        plt.plot(conv_manual, label='Manual O(N²)', linewidth=2)
        plt.plot(conv_lib, '--', label='NumPy convolve',
                 linewidth=2, alpha=0.8)
        plt.plot(conv_fft, ':', label='FFT-based O(N log N)',
                 linewidth=2, alpha=0.8)
        plt.xlabel('Sample Index', fontsize=12)
        plt.ylabel('Amplitude', fontsize=12)
        plt.title('Convolution Comparison (Convolution Theorem)',
                  fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        self.plot_count += 1

        return error_manual_lib, error_manual_fft

    def plot_correlation_comparison(
        self,
        first_signal: np.ndarray,
        second_signal: np.ndarray
    ) -> Tuple[float, float]:
        corr_manual = CorrelationOperator.cross_manual(
            first_signal, second_signal)
        corr_lib = CorrelationOperator.cross_library(
            first_signal, second_signal)
        corr_fft = CorrelationOperator.fast_via_fft(
            first_signal, second_signal)

        error_manual_lib = np.max(np.abs(corr_manual - corr_lib))
        error_manual_fft = np.max(np.abs(corr_manual - corr_fft))

        plt.figure(figsize=(12, 6))
        plt.plot(corr_manual, label='Manual O(N²)', linewidth=2)
        plt.plot(corr_lib, '--', label='NumPy correlate',
                 linewidth=2, alpha=0.8)
        plt.plot(corr_fft, ':', label='FFT-based O(N log N)',
                 linewidth=2, alpha=0.8)
        plt.xlabel('Sample Index', fontsize=12)
        plt.ylabel('Amplitude', fontsize=12)
        plt.title('Cross-Correlation Comparison (Correlation Theorem)',
                  fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        self.plot_count += 1

        return error_manual_lib, error_manual_fft

    def plot_dft_idft_verification(
        self,
        original_signal: np.ndarray,
        use_manual: bool = True
    ) -> float:
        signal_array = np.asarray(original_signal, dtype=float)

        if use_manual:
            frequency_domain = DiscreteFourierTransform.forward(signal_array)
            reconstructed = DiscreteFourierTransform.inverse(frequency_domain)
            method_label = 'Manual DFT/IDFT'
        else:
            frequency_domain = DiscreteFourierTransform.forward_library(
                signal_array)
            reconstructed = DiscreteFourierTransform.inverse_library(
                frequency_domain)
            method_label = 'NumPy FFT/IFFT'

        reconstruction_error = np.max(
            np.abs(signal_array - np.real(reconstructed)))

        plt.figure(figsize=(12, 6))
        plt.subplot(2, 1, 1)
        plt.plot(signal_array, label='Original', linewidth=2)
        plt.plot(np.real(reconstructed), '--',
                 label='Reconstructed', linewidth=2, alpha=0.8)
        plt.xlabel('Sample Index', fontsize=12)
        plt.ylabel('Amplitude', fontsize=12)
        plt.title(f'{method_label} - Signal Comparison',
                  fontsize=13, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)

        plt.subplot(2, 1, 2)
        error_signal = signal_array - np.real(reconstructed)
        plt.plot(error_signal, label='Reconstruction Error',
                 linewidth=2, color='red')
        plt.xlabel('Sample Index', fontsize=12)
        plt.ylabel('Error', fontsize=12)
        plt.title(
            f'Reconstruction Error (max = {reconstruction_error:.2e})', fontsize=13, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        self.plot_count += 1

        return reconstruction_error

    def plot_benchmark_results(
        self,
        sizes: List[int],
        manual_times: List[float],
        library_times: List[float],
        fft_times: List[float]
    ) -> None:
        plt.figure(figsize=(12, 6))
        plt.loglog(sizes, manual_times, 'o-',
                   label='Manual O(N²)', linewidth=2, markersize=8)
        plt.loglog(sizes, library_times, 's-',
                   label='NumPy Library', linewidth=2, markersize=8)
        plt.loglog(sizes, fft_times, '^-',
                   label='FFT-based O(N log N)', linewidth=2, markersize=8)
        plt.xlabel('Signal Size N', fontsize=12)
        plt.ylabel('Execution Time, s', fontsize=12)
        plt.title('Convolution Algorithm Performance Comparison',
                  fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, which='both')
        plt.tight_layout()
        self.plot_count += 1

    def plot_autocorrelation_comparison(self, signal: np.ndarray, signal_label: str = 'Signal') -> Tuple[float, float]:
        corr_manual = CorrelationOperator.auto_manual(signal)
        corr_lib = CorrelationOperator.auto_library(signal)
        corr_fft = CorrelationOperator.auto_fast_via_fft(signal)

        error_manual_lib = np.max(np.abs(corr_manual - corr_lib))
        error_manual_fft = np.max(np.abs(corr_manual - corr_fft))

        plt.figure(figsize=(12, 6))
        plt.plot(corr_manual, label='Manual O(N²)', linewidth=2)
        plt.plot(corr_lib, '--', label='NumPy correlate',
                 linewidth=2, alpha=0.8)
        plt.plot(corr_fft, ':', label='FFT-based O(N log N)',
                 linewidth=2, alpha=0.8)
        plt.xlabel('Sample Index', fontsize=12)
        plt.ylabel('Amplitude', fontsize=12)
        plt.title(
            f'Autocorrelation Comparison - {signal_label}', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        self.plot_count += 1

        return error_manual_lib, error_manual_fft

    def get_plot_count(self) -> int:
        return self.plot_count
