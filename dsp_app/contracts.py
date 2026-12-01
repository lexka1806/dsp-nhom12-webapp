"""TV1-owned data interfaces. DSP algorithms belong to TV2/TV3.

Dataclasses do not silently cast, normalize or reshape audio. Array validation
is explicit; frozen=True does not itself make a NumPy array immutable.
"""

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from numpy.typing import NDArray

from .errors import ValidationError

CONTRACT_VERSION = "1.0"
SUPPORTED_BITS = (4, 8, 12, 16)
AudioArray = NDArray[np.float64]
CodeArray = NDArray[np.int32]
SqnrStatus = Literal["finite", "zero_error", "silent_exact", "zero_signal"]


@dataclass(frozen=True)
class AudioBuffer:
    samples: AudioArray
    sample_rate: int
    source_id: str
    source_subtype: str


@dataclass(frozen=True)
class QuantizationResult:
    audio: AudioBuffer
    codes: CodeArray
    bits: int
    step: float
    saturation_count: int


@dataclass(frozen=True)
class ChannelMetrics:
    signal_power: float
    noise_power: float
    mse: float
    sqnr_db: float | None
    sqnr_status: SqnrStatus


@dataclass(frozen=True)
class Metrics:
    overall: ChannelMetrics
    channels: tuple[ChannelMetrics, ...]


@dataclass(frozen=True)
class AnalysisResult:
    reference: AudioBuffer
    quantization: QuantizationResult
    error: AudioArray
    metrics: Metrics
    run_id: str


@dataclass(frozen=True)
class Spectrum:
    frequency_hz: NDArray[np.float64]
    amplitude_dbfs: NDArray[np.float64]
    channel: int
    n_fft: int
    window: str


QuantizeFn = Callable[[AudioBuffer, int], QuantizationResult]
ErrorFn = Callable[[AudioBuffer, AudioBuffer], AudioArray]
MetricsFn = Callable[[AudioBuffer, AudioBuffer], Metrics]


def validate_bits(bits: int) -> None:
    """Reject bool, implicit casts and unsupported simulation resolutions."""
    if type(bits) is not int:
        raise TypeError("bits must be a Python int, not bool/float/string")
    if bits not in SUPPORTED_BITS:
        raise ValidationError(f"bits must be one of {SUPPORTED_BITS}")


def validate_audio(audio: AudioBuffer) -> None:
    """Check the common representation without changing the caller's data."""
    if not isinstance(audio, AudioBuffer):
        raise TypeError("audio must be AudioBuffer")
    if not isinstance(audio.samples, np.ndarray):
        raise TypeError("samples must be a NumPy array")
    if audio.samples.dtype != np.dtype(np.float64):
        raise TypeError("samples must have dtype float64; convert at audio IO")
    if audio.samples.ndim != 2:
        raise ValidationError("samples must have shape (N,C), including mono (N,1)")
    frames, channels = audio.samples.shape
    if frames < 1 or channels not in (1, 2):
        raise ValidationError("samples require N>=1 and C in {1,2}")
    if not np.isfinite(audio.samples).all():
        raise ValidationError("samples must not contain NaN or infinity")
    if (np.abs(audio.samples) > 1.0).any():
        raise ValidationError("samples must be within [-1,1]; no automatic clipping")
    if type(audio.sample_rate) is not int:
        raise TypeError("sample_rate must be a Python int in Hz")
    if not 8_000 <= audio.sample_rate <= 96_000:
        raise ValidationError("sample_rate must be between 8000 and 96000 Hz")
    for field_name in ("source_id", "source_subtype"):
        field_value = getattr(audio, field_name)
        if not isinstance(field_value, str):
            raise TypeError(f"{field_name} must be a string")
        if not field_value.strip():
            raise ValidationError(f"{field_name} must not be empty")


def validate_quantization(result: QuantizationResult) -> None:
    """Check the shared signed PCM grid before consuming a quantized result."""
    if not isinstance(result, QuantizationResult):
        raise TypeError("result must be QuantizationResult")
    validate_bits(result.bits)
    validate_audio(result.audio)
    if not isinstance(result.codes, np.ndarray) or result.codes.dtype != np.dtype(np.int32):
        raise TypeError("quantizer codes must be an int32 NumPy array")
    if result.codes.shape != result.audio.samples.shape:
        raise ValidationError("codes must match quantized audio shape (N,C)")
    if result.step != 2.0 / (2**result.bits):
        raise ValidationError("quantizer step violates the signed PCM grid contract")
    limit = 2 ** (result.bits - 1)
    if ((result.codes < -limit) | (result.codes >= limit)).any():
        raise ValidationError("quantizer codes are outside the agreed range")
    if not np.array_equal(result.audio.samples, result.codes * result.step):
        raise ValidationError("quantized samples do not match codes * step")
    if type(result.saturation_count) is not int:
        raise TypeError("saturation_count must be a Python int")
    if not 0 <= result.saturation_count <= result.audio.samples.size:
        raise ValidationError("saturation_count exceeds the number of samples")
