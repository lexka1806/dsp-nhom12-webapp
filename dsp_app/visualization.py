"""Build figures from the shared analysis results for TV5 and the report."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import ceil, isfinite

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .contracts import AnalysisResult, validate_bits
from .errors import ValidationError
from .spectrum import compute_spectrum


_REFERENCE = "#2a78d6"
_QUANTIZED = "#eb6834"
_ERROR = "#52514e"
_SURFACE = "#fcfcfb"


def _style(axes: Axes, title: str, xlabel: str, ylabel: str) -> None:
    axes.set(title=title, xlabel=xlabel, ylabel=ylabel, facecolor=_SURFACE)
    axes.grid(True, color="#d9d8d4", linewidth=0.6)
    axes.set_axisbelow(True)


def _time_window(
    result: AnalysisResult, channel: int, start_s: float, duration_s: float,
) -> tuple[slice, np.ndarray]:
    frames, channels = result.reference.samples.shape
    if type(channel) is not int or not 0 <= channel < channels:
        raise ValidationError("channel phải là chỉ số của một kênh hợp lệ")
    if not isfinite(start_s) or not isfinite(duration_s) or duration_s <= 0:
        raise ValidationError("Cửa sổ thời gian cần mốc bắt đầu hữu hạn và độ dài dương")

    rate = result.reference.sample_rate
    end_s = min(start_s + duration_s, frames / rate)
    if end_s <= 0 or start_s >= frames / rate:
        raise ValidationError("Cửa sổ thời gian nằm ngoài tín hiệu")
    first = ceil(max(0, start_s) * rate)
    stop = min(frames, ceil(end_s * rate))
    if first >= stop:
        raise ValidationError("Cửa sổ thời gian không chứa mẫu")
    return slice(first, stop), np.arange(first, stop) * (1000 / rate)


def plot_waveform(
    result: AnalysisResult, *, channel: int = 0, start_s: float = 0.0,
    duration_s: float = 0.02,
) -> Figure:
    """Compare original and quantized samples in a time window."""
    window, time_ms = _time_window(result, channel, start_s, duration_s)
    bits = result.quantization.bits
    figure = Figure(figsize=(8.5, 3.6), layout="constrained", facecolor=_SURFACE)
    axes = figure.subplots()
    _style(axes, f"Dạng sóng gốc và lượng tử · {bits} bit · Kênh {channel + 1}",
           "Thời gian (ms)", "Biên độ")
    axes.plot(time_ms, result.reference.samples[window, channel],
              color=_REFERENCE, label="Tín hiệu gốc x", marker="." if len(time_ms) == 1 else None)
    axes.step(time_ms, result.quantization.audio.samples[window, channel], where="post",
              color=_QUANTIZED, linestyle="--", label="Sau lượng tử y",
              marker="x" if len(time_ms) == 1 else None)
    axes.legend(loc="upper right")
    return figure


def plot_error(
    result: AnalysisResult, *, channel: int = 0, start_s: float = 0.0,
    duration_s: float = 0.02,
) -> Figure:
    """Plot the signed error supplied by TV2 for the selected channel."""
    window, time_ms = _time_window(result, channel, start_s, duration_s)
    figure = Figure(figsize=(8.5, 3.6), layout="constrained", facecolor=_SURFACE)
    axes = figure.subplots()
    _style(axes, f"Sai số lượng tử x − y · {result.quantization.bits} bit · Kênh {channel + 1}",
           "Thời gian (ms)", "Sai số biên độ")
    axes.plot(time_ms, result.error[window, channel], color=_ERROR,
              marker="." if len(time_ms) == 1 else None)
    return figure


def plot_spectra(result: AnalysisResult, *, channel: int = 0) -> Figure:
    """Compare the full spectra of x, y and e on the same frequency scale."""
    reference = compute_spectrum(result.reference, channel=channel)
    quantized = compute_spectrum(result.quantization.audio, channel=channel)
    error_audio = replace(result.reference, samples=result.error)
    error = compute_spectrum(error_audio, channel=channel)

    figure = Figure(figsize=(8.5, 4.2), layout="constrained", facecolor=_SURFACE)
    axes = figure.subplots()
    _style(axes, f"Phổ FFT · {result.quantization.bits} bit · Kênh {channel + 1} · Hann",
           "Tần số (Hz)", "Biên độ (dBFS)")
    axes.plot(reference.frequency_hz, reference.amplitude_dbfs,
              color=_REFERENCE, label="Tín hiệu gốc x")
    axes.plot(quantized.frequency_hz, quantized.amplitude_dbfs,
              color=_QUANTIZED, linestyle="--", label="Sau lượng tử y")
    axes.plot(error.frequency_hz, error.amplitude_dbfs,
              color=_ERROR, linestyle=":", label="Sai số x − y")
    axes.set_xlim(0, result.reference.sample_rate / 2)
    axes.legend(loc="best")
    return figure


def plot_sqnr(
    results: Sequence[AnalysisResult], *, theory_db: Mapping[int, float] | None = None,
    theory_note: str | None = None,
) -> Figure:
    """Compare overall SQNR and MSE at different bit depths for one input."""
    if not results:
        raise ValidationError("Cần ít nhất một kết quả để so sánh")
    first = results[0].reference
    metrics_by_bit = {}
    for result in results:
        bits = result.quantization.bits
        validate_bits(bits)
        if bits in metrics_by_bit:
            raise ValidationError("Không được trùng số bit trong một phép so sánh")
        reference = result.reference
        if (reference.source_id != first.source_id or
                reference.source_subtype != first.source_subtype or
                reference.sample_rate != first.sample_rate or
                not np.array_equal(reference.samples, first.samples)):
            raise ValidationError("Các kết quả phải dùng cùng tín hiệu gốc")
        metrics_by_bit[bits] = result.metrics.overall

    bits_order = sorted(metrics_by_bit)
    metrics = [metrics_by_bit[bits] for bits in bits_order]
    figure = Figure(figsize=(8.5, 5.6), layout="constrained", facecolor=_SURFACE)
    sqnr_axes, mse_axes = figure.subplots(2, 1, sharex=True)
    _style(sqnr_axes, "SQNR tổng thể theo độ phân giải", "", "SQNR (dB)")
    _style(mse_axes, "MSE tổng thể theo độ phân giải", "Độ phân giải (bit)", "MSE (biên độ²)")
    mse_axes.set_xticks(bits_order)
    mse_axes.set_xlim(bits_order[0] - 0.6, bits_order[-1] + 0.6)

    sqnr_values = [item.sqnr_db if item.sqnr_status == "finite" else np.nan for item in metrics]
    sqnr_axes.plot(bits_order, sqnr_values, "o-", color=_REFERENCE, label="Thực nghiệm")
    if theory_db:
        theory_values = [theory_db.get(bits, np.nan) for bits in bits_order]
        sqnr_axes.plot(bits_order, theory_values, "s--", color=_QUANTIZED,
                       label=theory_note or "Tham chiếu lý thuyết")
        sqnr_axes.legend(loc="best")

    positive_mse = [item.mse if item.mse > 0 else np.nan for item in metrics]
    if any(item.mse > 0 for item in metrics):
        mse_axes.set_yscale("log")
        mse_axes.plot(bits_order, positive_mse, "o-", color=_REFERENCE)
    else:
        mse_axes.set_yticks([])

    # Keep non-finite SQNR and zero MSE explicit without placing fake values on the axes.
    status_labels = {"zero_error": "+∞", "silent_exact": "N/A (im lặng)", "zero_signal": "−∞"}
    for bits, item in zip(bits_order, metrics):
        if item.sqnr_status in status_labels:
            sqnr_axes.text(bits, 0.9, status_labels[item.sqnr_status],
                           transform=sqnr_axes.get_xaxis_transform(), ha="center", va="top")
        if item.mse == 0:
            mse_axes.text(bits, 0.9, "MSE = 0", transform=mse_axes.get_xaxis_transform(),
                          ha="center", va="top")
    return figure
