import numpy as np
from typing import Union
from .convolution import ConvolutionOperator


class CorrelationOperator:
    @staticmethod
    def cross_manual(
        first_signal: Union[np.ndarray, list],
        second_signal: Union[np.ndarray, list]
    ) -> np.ndarray:
        return ConvolutionOperator.linear_manual(first_signal, second_signal[::-1])

    @staticmethod
    def auto_manual(signal: Union[np.ndarray, list]) -> np.ndarray:
        return CorrelationOperator.cross_manual(signal, signal)

    @staticmethod
    def cross_library(
        first_signal: Union[np.ndarray, list], 
        second_signal: Union[np.ndarray, list]
    ) -> np.ndarray:
        return np.correlate(first_signal, second_signal, mode='full')

    @staticmethod
    def auto_library(signal: Union[np.ndarray, list]) -> np.ndarray:
        return np.correlate(signal, signal, mode='full')

    @staticmethod
    def fast_via_fft(
        first_signal: Union[np.ndarray, list],
        second_signal: Union[np.ndarray, list]
    ) -> np.ndarray:
        first_array = np.asarray(first_signal, dtype=float)
        second_array = np.asarray(second_signal, dtype=float)
        first_length = len(first_array)
        second_length = len(second_array)
        output_length = first_length + second_length - 1

        fft_size = 1
        while fft_size < output_length:
            fft_size <<= 1

        first_fft = np.fft.fft(first_array, n=fft_size)
        second_fft = np.fft.fft(second_array, n=fft_size)
        product_fft = first_fft * np.conj(second_fft)
        result = np.fft.ifft(product_fft)

        return np.real(result[:output_length])

    @staticmethod
    def auto_fast_via_fft(signal: Union[np.ndarray, list]) -> np.ndarray:
        return CorrelationOperator.fast_via_fft(signal, signal)
