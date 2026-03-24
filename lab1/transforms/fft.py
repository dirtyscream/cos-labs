import numpy as np
from typing import Union


class FastFourierTransform:
    @staticmethod
    def _bit_reverse_index(index: int, num_bits: int) -> int:
        reversed_index = 0
        for bit_position in range(num_bits):
            reversed_index = (reversed_index << 1) | (index & 1)
            index >>= 1
        return reversed_index

    @staticmethod
    def decimation_in_time(signal: Union[np.ndarray, list]) -> np.ndarray:
        signal_array = np.asarray(signal, dtype=complex)
        signal_length = signal_array.size

        if signal_length == 1:
            return signal_array

        if signal_length & (signal_length - 1) != 0:
            next_power_of_two = 1
            while next_power_of_two < signal_length:
                next_power_of_two <<= 1
            padded_signal = np.zeros(next_power_of_two, dtype=complex)
            padded_signal[:signal_length] = signal_array
            signal_array = padded_signal
            signal_length = next_power_of_two

        even_samples = FastFourierTransform.decimation_in_time(
            signal_array[::2])
        odd_samples = FastFourierTransform.decimation_in_time(
            signal_array[1::2])

        frequency_domain = np.zeros(signal_length, dtype=complex)
        half_length = signal_length // 2

        for frequency_bin in range(half_length):
            twiddle_factor = np.exp(-2j * np.pi *
                                    frequency_bin / signal_length)
            butterfly_top = even_samples[frequency_bin] + \
                twiddle_factor * odd_samples[frequency_bin]
            butterfly_bottom = even_samples[frequency_bin] - \
                twiddle_factor * odd_samples[frequency_bin]
            frequency_domain[frequency_bin] = butterfly_top
            frequency_domain[frequency_bin + half_length] = butterfly_bottom

        return frequency_domain

    @staticmethod
    def decimation_in_frequency(signal: Union[np.ndarray, list]) -> np.ndarray:
        signal_array = np.asarray(signal, dtype=complex)
        signal_length = signal_array.size

        if signal_length == 1:
            return signal_array

        if signal_length & (signal_length - 1) != 0:
            next_power_of_two = 1
            while next_power_of_two < signal_length:
                next_power_of_two <<= 1
            padded_signal = np.zeros(next_power_of_two, dtype=complex)
            padded_signal[:signal_length] = signal_array
            signal_array = padded_signal
            signal_length = next_power_of_two

        half_length = signal_length // 2
        butterfly_top = signal_array[:half_length] + signal_array[half_length:]
        butterfly_bottom = (signal_array[:half_length] - signal_array[half_length:]) * np.exp(
            -2j * np.pi * np.arange(half_length) / signal_length
        )

        top_fft = FastFourierTransform.decimation_in_frequency(butterfly_top)
        bottom_fft = FastFourierTransform.decimation_in_frequency(
            butterfly_bottom)

        frequency_domain = np.zeros(signal_length, dtype=complex)
        frequency_domain[::2] = top_fft
        frequency_domain[1::2] = bottom_fft

        return frequency_domain

    @staticmethod
    def forward_library(signal: Union[np.ndarray, list]) -> np.ndarray:
        return np.fft.fft(signal)

    @staticmethod
    def inverse_library(frequency_domain: Union[np.ndarray, list]) -> np.ndarray:
        return np.fft.ifft(frequency_domain)
