import argparse
import sys
import numpy as np
import time
import matplotlib
if sys.platform == 'darwin':
    matplotlib.use('macosx')
else:
    matplotlib.use('TkAgg')
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]
from pathlib import Path
from signal_generator import generate_organ_signal
from transforms.dft import DiscreteFourierTransform
from transforms.fft import FastFourierTransform
from operations.convolution import ConvolutionOperator
from operations.correlation import CorrelationOperator
from visualization.plots import PlotGenerator
from audio import save_wav, play


def benchmark_convolution_performance(max_power: int = 13) -> tuple:
    sizes = []
    manual_times = []
    library_times = []
    fft_times = []

    print('N\t\tManual O(N²)\t\tNumPy Library\t\tFFT O(N log N)')
    print('-' * 70)

    for power in range(8, max_power + 1):
        signal_size = 2 ** power
        first_signal = np.random.randn(signal_size)
        second_signal = np.random.randn(signal_size)

        start_time = time.time()
        ConvolutionOperator.linear_manual(first_signal, second_signal)
        manual_time = time.time() - start_time

        start_time = time.time()
        ConvolutionOperator.linear_library(first_signal, second_signal)
        library_time = time.time() - start_time

        start_time = time.time()
        ConvolutionOperator.fast_via_fft(first_signal, second_signal)
        fft_time = time.time() - start_time

        sizes.append(signal_size)
        manual_times.append(manual_time)
        library_times.append(library_time)
        fft_times.append(fft_time)

        print(
            f'{signal_size}\t\t{manual_time:.6f}\t\t{library_time:.6f}\t\t{fft_time:.6f}')

    return sizes, manual_times, library_times, fft_times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--play', action='store_true',
                        help='Play generated audio')
    parser.add_argument('--no-save', action='store_true',
                        help='Skip saving WAV files')
    parser.add_argument('--save-figs', action='store_true',
                        help='Save plots to output/plots/ instead of displaying')
    args = parser.parse_args()

    sample_rate = 44100
    duration = 0.5

    organ_c4_amplitudes = [1.0, 0.5, 0.3, 0.1]
    organ_c4_frequency = 262.0
    organ_c4_harmonics = [1, 2, 4, 8]
    organ_c4_phase = 0.0

    organ_e4_amplitudes = [1.0, 0.4, 0.2, 0.1]
    organ_e4_frequency = 330.0
    organ_e4_harmonics = [1, 2, 4, 8]
    organ_e4_phase = 0.0

    time_array, organ_c4_signal = generate_organ_signal(
        organ_c4_amplitudes,
        organ_c4_frequency,
        organ_c4_harmonics,
        organ_c4_phase,
        duration,
        sample_rate
    )

    _, organ_e4_signal = generate_organ_signal(
        organ_e4_amplitudes,
        organ_e4_frequency,
        organ_e4_harmonics,
        organ_e4_phase,
        duration,
        sample_rate
    )

    plotter = PlotGenerator(sample_rate)

    plotter.plot_time_domain_overview(
        time_array,
        organ_c4_signal,
        organ_e4_signal,
        first_label='x(t) = Organ C4',
        second_label='y(t) = Organ E4'
    )

    plotter.plot_time_domain_zoom(
        time_array,
        organ_c4_signal,
        organ_e4_signal,
        first_label='x(t) = Organ C4',
        second_label='y(t) = Organ E4',
        max_time=0.01
    )

    plotter.plot_amplitude_spectrum(
        organ_c4_signal, title_prefix='x(t) - Organ C4')
    plotter.plot_phase_spectrum(
        organ_c4_signal, title_prefix='x(t) - Organ C4')
    plotter.plot_amplitude_spectrum(
        organ_c4_signal, title_prefix='x(t) - Organ C4 (Manual DFT)', use_manual_dft=True)
    plotter.plot_phase_spectrum(
        organ_c4_signal, title_prefix='x(t) - Organ C4 (Manual DFT)', use_manual_dft=True)

    plotter.plot_amplitude_spectrum(
        organ_e4_signal, title_prefix='y(t) - Organ E4')
    plotter.plot_phase_spectrum(
        organ_e4_signal, title_prefix='y(t) - Organ E4')
    plotter.plot_amplitude_spectrum(
        organ_e4_signal, title_prefix='y(t) - Organ E4 (Manual DFT)', use_manual_dft=True)
    plotter.plot_phase_spectrum(
        organ_e4_signal, title_prefix='y(t) - Organ E4 (Manual DFT)', use_manual_dft=True)

    convolution_result_manual = ConvolutionOperator.linear_manual(
        organ_c4_signal, organ_e4_signal)
    plotter.plot_amplitude_spectrum(
        convolution_result_manual, title_prefix='x*y (Manual Convolution)')
    plotter.plot_phase_spectrum(
        convolution_result_manual, title_prefix='x*y (Manual Convolution)')

    convolution_result_fft = ConvolutionOperator.fast_via_fft(
        organ_c4_signal, organ_e4_signal)
    plotter.plot_amplitude_spectrum(
        convolution_result_fft, title_prefix='x*y (FFT Convolution)')
    plotter.plot_phase_spectrum(
        convolution_result_fft, title_prefix='x*y (FFT Convolution)')

    correlation_result_manual = CorrelationOperator.cross_manual(
        organ_c4_signal, organ_e4_signal)
    plotter.plot_amplitude_spectrum(
        correlation_result_manual, title_prefix='R_xy (Manual Correlation)')
    plotter.plot_phase_spectrum(
        correlation_result_manual, title_prefix='R_xy (Manual Correlation)')

    correlation_result_fft = CorrelationOperator.fast_via_fft(
        organ_c4_signal, organ_e4_signal)
    plotter.plot_amplitude_spectrum(
        correlation_result_fft, title_prefix='R_xy (FFT Correlation)')
    plotter.plot_phase_spectrum(
        correlation_result_fft, title_prefix='R_xy (FFT Correlation)')

    test_signal_length = 256
    test_signal_c4 = organ_c4_signal[:test_signal_length]
    test_signal_e4 = organ_e4_signal[:test_signal_length]

    error_conv_lib, error_conv_fft = plotter.plot_convolution_comparison(
        test_signal_c4, test_signal_e4)
    print(f'\nConvolution comparison errors:')
    print(f'  Manual vs NumPy: {error_conv_lib:.2e}')
    print(f'  Manual vs FFT: {error_conv_fft:.2e}')

    error_corr_lib, error_corr_fft = plotter.plot_correlation_comparison(
        test_signal_c4, test_signal_e4)
    print(f'\nCorrelation comparison errors:')
    print(f'  Manual vs NumPy: {error_corr_lib:.2e}')
    print(f'  Manual vs FFT: {error_corr_fft:.2e}')

    dft_error_manual = plotter.plot_dft_idft_verification(
        test_signal_c4, use_manual=True)
    print(
        f'\nDFT/IDFT verification (manual): max error = {dft_error_manual:.2e}')

    dft_error_library = plotter.plot_dft_idft_verification(
        test_signal_c4, use_manual=False)
    print(
        f'DFT/IDFT verification (NumPy): max error = {dft_error_library:.2e}')

    error_auto_lib, error_auto_fft = plotter.plot_autocorrelation_comparison(
        test_signal_c4, 'Organ C4')
    print(f'\nAutocorrelation comparison errors:')
    print(f'  Manual vs NumPy: {error_auto_lib:.2e}')
    print(f'  Manual vs FFT: {error_auto_fft:.2e}')

    sizes, manual_times, library_times, fft_times = benchmark_convolution_performance(
        max_power=13)
    plotter.plot_benchmark_results(
        sizes, manual_times, library_times, fft_times)

    output_dir = Path('output')
    if not args.no_save:
        output_dir.mkdir(exist_ok=True)
        save_wav(organ_c4_signal, output_dir / 'organ_c4.wav', sample_rate)
        save_wav(organ_e4_signal, output_dir / 'organ_e4.wav', sample_rate)
        save_wav(convolution_result_fft, output_dir /
                 'convolution.wav', sample_rate)
        save_wav(correlation_result_manual, output_dir /
                 'correlation.wav', sample_rate)
        print(f'\nAudio saved to {output_dir.absolute()}/')

    if args.play:
        print('\nPlaying Organ C4...')
        play(organ_c4_signal, sample_rate)
        print('Playing Organ E4...')
        play(organ_e4_signal, sample_rate)
        print('Playing Convolution...')
        play(convolution_result_fft, sample_rate)

    print(f'\nTotal plots generated: {plotter.get_plot_count()}')

    if args.save_figs:
        figs_dir = Path('output/plots')
        figs_dir.mkdir(parents=True, exist_ok=True)
        for i, fig in enumerate(plt.get_fignums()):
            plt.figure(fig).savefig(
                figs_dir / f'plot_{i+1:02d}.png', dpi=150, bbox_inches='tight')
        plt.close('all')
        print(f'Plots saved to {figs_dir.absolute()}/')
    else:
        plt.show()


if __name__ == '__main__':
    main()
