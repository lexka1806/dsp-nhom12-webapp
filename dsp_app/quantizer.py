"""TV3's signed mid-tread quantizer, using the shared audio contract."""

from dataclasses import replace

import numpy as np

from .contracts import AudioBuffer, QuantizationResult, validate_audio, validate_bits


def quantize(audio: AudioBuffer, bits: int) -> QuantizationResult:
    """Quantize each sample in its original channel and report clamped codes."""
    validate_audio(audio)
    validate_bits(bits)
    step = 2.0 / (2**bits)
    limit = 2 ** (bits - 1)
    rounded = np.floor(audio.samples / step + 0.5)
    saturation = int(np.count_nonzero((rounded < -limit) | (rounded >= limit)))
    codes = np.clip(rounded, -limit, limit - 1).astype(np.int32)
    return QuantizationResult(
        audio=replace(audio, samples=codes * step),
        codes=codes,
        bits=bits,
        step=step,
        saturation_count=saturation,
    )


def code_to_twos_complement(codes: np.ndarray, bits: int) -> np.ndarray:
    """Convert signed quantizer codes to unsigned two's-complement values."""
    validate_bits(bits)
    values = np.asarray(codes)
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError("codes must contain integers")
    limit = 2 ** (bits - 1)
    if np.any(values < -limit) or np.any(values >= limit):
        raise ValueError(f"codes must be in [{-limit}, {limit - 1}] for {bits}-bit")
    mask = (1 << bits) - 1
    return np.bitwise_and(values.astype(np.int64), mask).astype(np.int32)


def to_binary_strings(values: np.ndarray, bits: int) -> list[str]:
    """Format unsigned two's-complement values as fixed-width binary strings."""
    validate_bits(bits)
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError("values must contain integers")
    limit = 1 << bits
    if np.any(array < 0) or np.any(array >= limit):
        raise ValueError(f"values must be in [0, {limit - 1}] for {bits}-bit")
    return [format(int(value), f"0{bits}b") for value in array.reshape(-1)]
