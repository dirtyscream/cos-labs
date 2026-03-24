import numpy as np
from typing import Union


class DiscreteFourierTransform:

    @staticmethod
    def forward(signal: Union[np.ndarray, list]) -> np.ndarray:
        signal_array = np.asarray(signal, dtype=complex)
        signal_length = signal_array.size
        frequency_domain = np.zeros(signal_length, dtype=complex)

        n = np.arange(signal_length)
        for frequency_bin in range(signal_length):
            twiddle = np.exp(-2j * np.pi * frequency_bin * n / signal_length)
            frequency_domain[frequency_bin] = np.sum(signal_array * twiddle)

        return frequency_domain

    @staticmethod
    def inverse(frequency_domain: Union[np.ndarray, list]) -> np.ndarray:
        frequency_array = np.asarray(frequency_domain, dtype=complex)
        signal_length = frequency_array.size
        time_domain = np.zeros(signal_length, dtype=complex)

        k = np.arange(signal_length)
        for time_sample in range(signal_length):
            twiddle = np.exp(2j * np.pi * k * time_sample / signal_length)
            time_domain[time_sample] = np.sum(
                frequency_array * twiddle) / signal_length

        return time_domain

    @staticmethod
    def forward_library(signal: Union[np.ndarray, list]) -> np.ndarray:
        return np.fft.fft(signal)

    @staticmethod
    def inverse_library(frequency_domain: Union[np.ndarray, list]) -> np.ndarray:
        return np.fft.ifft(frequency_domain)
