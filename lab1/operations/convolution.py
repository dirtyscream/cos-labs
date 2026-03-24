import numpy as np
from typing import Union


class ConvolutionOperator:
    @staticmethod
    def linear_manual(
        first_signal: Union[np.ndarray, list],
        second_signal: Union[np.ndarray, list]
    ) -> np.ndarray:
        first_array = np.asarray(first_signal, dtype=float)
        second_array = np.asarray(second_signal, dtype=float)
        first_length = len(first_array)
        second_length = len(second_array)
        output_length = first_length + second_length - 1
        output = np.zeros(output_length)

        for output_index in range(output_length):
            k_min = max(0, output_index - (second_length - 1))
            k_max = min(output_index, first_length - 1)
            output[output_index] = np.dot(
                first_array[k_min:k_max + 1],
                second_array[output_index -
                             k_max:output_index - k_min + 1][::-1]
            )

        return output

    @staticmethod
    def circular_manual(
        first_signal: Union[np.ndarray, list],
        second_signal: Union[np.ndarray, list]
    ) -> np.ndarray:
        first_array = np.asarray(first_signal, dtype=float)
        second_array = np.asarray(second_signal, dtype=float)
        signal_length = len(first_array)

        if len(second_array) != signal_length:
            raise ValueError(
                "Signals must have equal length for circular convolution")

        output = np.zeros(signal_length)

        k = np.arange(signal_length)
        for output_index in range(signal_length):
            idx = (output_index - k) % signal_length
            output[output_index] = np.dot(first_array, second_array[idx])

        return output

    @staticmethod
    def linear_library(
        first_signal: Union[np.ndarray, list],
        second_signal: Union[np.ndarray, list]
    ) -> np.ndarray:
        return np.convolve(first_signal, second_signal, mode='full')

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
        product_fft = first_fft * second_fft
        result = np.fft.ifft(product_fft)

        return np.real(result[:output_length])
