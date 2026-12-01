"""TV1 orchestration of quantization and SQNR measurement.

Normal callers use analyze_audio(audio, bits). Tests can supply explicit
overrides. Absent modules raise ModuleNotReadyError.
"""

from hashlib import sha256
from importlib import import_module
import math

import numpy as np

from .contracts import (
    CONTRACT_VERSION, AnalysisResult, AudioBuffer, ChannelMetrics, ErrorFn,
    Metrics, MetricsFn, QuantizationResult, QuantizeFn, validate_audio,
    validate_bits, validate_quantization,
)
from .errors import ModuleNotReadyError, ValidationError


def _load_function(module_name: str, function_name: str, owner: str):
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise  # A missing dependency inside a delivered module is a real error.
        raise ModuleNotReadyError(
            f"{owner} has not delivered {module_name}.{function_name}"
        ) from exc
    function = getattr(module, function_name, None)
    if not callable(function):
        raise ModuleNotReadyError(f"{module_name}.{function_name} must be callable")
    return function


def _snapshot(audio: AudioBuffer) -> AudioBuffer:
    samples = audio.samples.copy()
    samples.flags.writeable = False
    return AudioBuffer(samples, audio.sample_rate, audio.source_id, audio.source_subtype)


def _validate_pair(reference: AudioBuffer, quantized: AudioBuffer) -> None:
    if reference.samples.shape != quantized.samples.shape:
        raise ValidationError("quantizer changed (N,C); no broadcasting is allowed")
    if reference.sample_rate != quantized.sample_rate:
        raise ValidationError("quantizer changed sample_rate")
    if (reference.source_id, reference.source_subtype) != (
        quantized.source_id, quantized.source_subtype
    ):
        raise ValidationError("quantizer must preserve reference source provenance")


def _validate_quantization(q: QuantizationResult, reference: AudioBuffer, bits: int) -> None:
    validate_quantization(q)
    if q.bits != bits:
        raise ValidationError("quantizer returned a different bit resolution")
    _validate_pair(reference, q.audio)


def _validate_channel_metrics(value: ChannelMetrics) -> None:
    if not isinstance(value, ChannelMetrics):
        raise TypeError("metrics entries must be ChannelMetrics")
    for field_name in ("signal_power", "noise_power", "mse"):
        number = getattr(value, field_name)
        if isinstance(number, (bool, np.bool_)) or not isinstance(number, (int, float, np.floating)):
            raise TypeError(f"{field_name} must be a real number")
        if not math.isfinite(number) or number < 0:
            raise ValidationError(f"{field_name} must be finite and nonnegative")
    if value.mse != value.noise_power:
        raise ValidationError("MSE and error power must agree")
    ps, pe, db = value.signal_power, value.noise_power, value.sqnr_db
    if db is not None and (
        isinstance(db, (bool, np.bool_)) or not isinstance(db, (int, float, np.floating))
    ):
        raise TypeError("sqnr_db must be a real number or None")
    if ps > 0 and pe > 0:
        valid = value.sqnr_status == "finite" and db is not None and math.isfinite(db)
    elif ps > 0 and pe == 0:
        valid = value.sqnr_status == "zero_error" and db == math.inf
    elif ps == 0 and pe == 0:
        valid = value.sqnr_status == "silent_exact" and db is None
    else:
        valid = value.sqnr_status == "zero_signal" and db == -math.inf
    if not valid:
        raise ValidationError("SQNR status/value is inconsistent with Ps and Pe")


def analyze_audio(
    audio: AudioBuffer,
    bits: int,
    *,
    quantize_fn: QuantizeFn | None = None,
    error_fn: ErrorFn | None = None,
    metrics_fn: MetricsFn | None = None,
) -> AnalysisResult:
    """Validate -> TV3 quantization -> TV2 error/metrics -> one immutable snapshot.

    Each module receives the same sample rate, shape and reference identity.
    """
    validate_audio(audio)
    validate_bits(bits)
    if quantize_fn is None:
        quantize_fn = _load_function("dsp_app.quantizer", "quantize", "TV3")
    if error_fn is None:
        error_fn = _load_function("dsp_app.metrics", "quantization_error", "TV2")
    if metrics_fn is None:
        metrics_fn = _load_function("dsp_app.metrics", "compute_metrics", "TV2")

    reference = _snapshot(audio)
    q = quantize_fn(reference, bits)
    _validate_quantization(q, reference, bits)
    codes = q.codes.copy()
    codes.flags.writeable = False
    q = QuantizationResult(_snapshot(q.audio), codes, bits, q.step, q.saturation_count)

    error = error_fn(reference, q.audio)
    if not isinstance(error, np.ndarray) or error.dtype != np.dtype(np.float64):
        raise TypeError("quantization_error must return a float64 NumPy array")
    if error.shape != reference.samples.shape or not np.isfinite(error).all():
        raise ValidationError("error must be finite and have reference shape (N,C)")
    error = error.copy()
    error.flags.writeable = False

    metrics = metrics_fn(reference, q.audio)
    if not isinstance(metrics, Metrics):
        raise TypeError("compute_metrics must return Metrics")
    if not isinstance(metrics.channels, tuple):
        raise TypeError("metrics.channels must be a tuple")
    if len(metrics.channels) != reference.samples.shape[1]:
        raise ValidationError("metrics need one result per audio channel")
    for item in (metrics.overall, *metrics.channels):
        _validate_channel_metrics(item)

    # Content identity for this snapshot, not a release provenance certificate.
    digest = sha256()
    digest.update(repr((CONTRACT_VERSION, audio.sample_rate, audio.source_id,
                        audio.source_subtype, audio.samples.shape, bits, metrics)).encode("utf-8"))
    for array in (reference.samples, q.codes, q.audio.samples, error):
        digest.update(array.tobytes(order="C"))
    return AnalysisResult(reference, q, error, metrics, digest.hexdigest())
