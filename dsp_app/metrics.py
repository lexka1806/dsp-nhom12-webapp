"""
TV2 - DSP Measurement Metrics.

Quy ước:
    x[n]: tín hiệu gốc (reference)
    y[n]: tín hiệu sau lượng tử hóa (quantized)
    e[n] = x[n] - y[n]

API tích hợp TV1:
    compute_metrics(reference, quantized) -> contracts.Metrics

Đầu vào:
    - AudioBuffer có thuộc tính .samples và .sample_rate
    - Hoặc mảng NumPy shape (N,) hoặc (N, C), C thuộc {1, 2}

Runner:
    calculate_all_metrics() và calculate_channel_metrics()
    tiếp tục trả về dictionary để tương thích experiment_runner.py.
"""

import math

import numpy as np

from .contracts import ChannelMetrics, Metrics


SUPPORTED_BITS = (4, 8, 12, 16)


def _unwrap(obj):
    """Trả về (samples, sample_rate); sample_rate=None với mảng thô."""
    if hasattr(obj, "samples"):
        return obj.samples, getattr(obj, "sample_rate", None)
    return obj, None


def _validate_signal(signal, name="signal"):
    """Chuyển tín hiệu thành float64 và kiểm tra dữ liệu."""
    raw, _ = _unwrap(signal)

    try:
        array = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải chứa dữ liệu số.") from exc

    if array.ndim not in (1, 2):
        raise ValueError(f"{name} phải có shape (N,) hoặc (N, C).")

    if array.size == 0 or array.shape[0] == 0:
        raise ValueError(f"{name} không được rỗng.")

    if array.ndim == 2 and array.shape[1] not in (1, 2):
        raise ValueError(f"{name} chỉ hỗ trợ 1 hoặc 2 kênh.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} chứa NaN hoặc Infinity.")

    return array


def _validate_pair(reference_signal, quantized_signal):
    """Kiểm tra shape và sample_rate của hai tín hiệu."""
    _, ref_fs = _unwrap(reference_signal)
    _, quantized_fs = _unwrap(quantized_signal)

    if (
        ref_fs is not None
        and quantized_fs is not None
        and ref_fs != quantized_fs
    ):
        raise ValueError(
            "sample_rate của reference và quantized khác nhau: "
            f"{ref_fs} != {quantized_fs}"
        )

    reference = _validate_signal(
        reference_signal,
        "reference_signal",
    )
    quantized = _validate_signal(
        quantized_signal,
        "quantized_signal",
    )

    if reference.shape != quantized.shape:
        raise ValueError(
            "Reference và quantized phải có cùng shape: "
            f"{reference.shape} != {quantized.shape}"
        )

    return reference, quantized


def quantization_error(reference_signal, quantized_signal):
    """
    Tính sai số lượng tử hóa:

        e[n] = x[n] - y[n]
    """
    reference, quantized = _validate_pair(
        reference_signal,
        quantized_signal,
    )

    return reference - quantized


def mean_squared_error(reference_signal, quantized_signal):
    """MSE = mean((x - y)^2), gộp tất cả mẫu và kênh."""
    error = quantization_error(
        reference_signal,
        quantized_signal,
    )

    return float(np.mean(np.square(error)))


def signal_power(reference_signal):
    """Signal Power = mean(x^2), gộp tất cả mẫu và kênh."""
    signal = _validate_signal(
        reference_signal,
        "reference_signal",
    )

    return float(np.mean(np.square(signal)))


def noise_power(reference_signal, quantized_signal):
    """Noise Power = mean((x - y)^2) = MSE."""
    return mean_squared_error(
        reference_signal,
        quantized_signal,
    )


def _sqnr_from_powers(signal_power_value, noise_power_value):
    """
    Trả về (SQNR_dB, status).

    Các trạng thái tuân theo SqnrStatus của TV1:
        finite
        zero_error
        silent_exact
        zero_signal
    """
    ps = float(signal_power_value)
    pn = float(noise_power_value)

    if ps == 0.0 and pn == 0.0:
        return None, "silent_exact"

    if pn == 0.0:
        return math.inf, "zero_error"

    if ps == 0.0:
        return -math.inf, "zero_signal"

    return float(10.0 * math.log10(ps / pn)), "finite"


def sqnr_db(reference_signal, quantized_signal):
    """
    Tính SQNR theo dB.

    Trường hợp tín hiệu gốc và sai số đều bằng 0:
        trả về None, status nội bộ là silent_exact.
    """
    ps = signal_power(reference_signal)
    pn = noise_power(
        reference_signal,
        quantized_signal,
    )

    value, _ = _sqnr_from_powers(ps, pn)

    return value


def theoretical_sine_sqnr_db(bits, amplitude=1.0):
    """
    SQNR tham chiếu cho sine với quantizer đều:

        SQNR_dB ≈ 6.02 * B + 1.76 + 20 * log10(A)

    A là biên độ đỉnh so với full-scale.
    Đây là giá trị tham chiếu lý thuyết, không phải kết quả đo.
    """
    if isinstance(bits, bool) or not isinstance(
        bits,
        (int, np.integer),
    ):
        raise TypeError("bits phải là số nguyên.")

    if int(bits) <= 0:
        raise ValueError("bits phải lớn hơn 0.")

    if isinstance(amplitude, bool) or not isinstance(
        amplitude,
        (int, float, np.number),
    ):
        raise TypeError("amplitude phải là số.")

    amplitude = float(amplitude)

    if (
        not math.isfinite(amplitude)
        or amplitude <= 0.0
        or amplitude > 1.0
    ):
        raise ValueError(
            "amplitude phải thỏa mãn 0 < A <= 1."
        )

    return float(
        6.02 * int(bits)
        + 1.76
        + 20.0 * math.log10(amplitude)
    )


def _metrics_for_array(reference, quantized):
    """
    Tính các chỉ số cho mảng đầu vào.

    Hàm nội bộ này phục vụ Runner và các hàm calculate_*.
    """
    error = reference - quantized

    ps = float(np.mean(np.square(reference)))
    pn = float(np.mean(np.square(error)))

    sqnr, status = _sqnr_from_powers(ps, pn)

    return {
        "samples": int(reference.shape[0]),
        "signal_power": ps,
        "noise_power": pn,
        "mse": pn,
        "sqnr_db": sqnr,
        "sqnr_status": status,
        "mean_error": float(np.mean(error)),
        "rms_error": float(np.sqrt(pn)),
        "peak_error": float(np.max(np.abs(error))),
    }


def calculate_all_metrics(reference_signal, quantized_signal):
    """
    Tính Metrics tổng hợp, trả về dictionary.

    Với stereo, các công suất tổng hợp được tính bằng cách
    lấy trung bình trên toàn bộ mẫu và kênh.
    """
    reference, quantized = _validate_pair(
        reference_signal,
        quantized_signal,
    )

    result = _metrics_for_array(
        reference,
        quantized,
    )

    result["channels"] = (
        1 if reference.ndim == 1
        else int(reference.shape[1])
    )

    return result


def calculate_channel_metrics(reference_signal, quantized_signal):
    """
    Tính Metrics riêng cho từng kênh.

    Trả về list[dict] để tương thích experiment_runner.py.
    """
    reference, quantized = _validate_pair(
        reference_signal,
        quantized_signal,
    )

    if reference.ndim == 1:
        reference = reference[:, np.newaxis]
        quantized = quantized[:, np.newaxis]

    results = []

    for channel_index in range(reference.shape[1]):
        item = _metrics_for_array(
            reference[:, channel_index],
            quantized[:, channel_index],
        )

        item["channel"] = channel_index + 1
        results.append(item)

    return results


def _to_channel_metrics(metric_dict):
    """
    Chuyển dictionary nội bộ thành ChannelMetrics của TV1.

    Chỉ đưa vào các trường được định nghĩa trong contracts.py.
    """
    return ChannelMetrics(
        signal_power=metric_dict["signal_power"],
        noise_power=metric_dict["noise_power"],
        mse=metric_dict["mse"],
        sqnr_db=metric_dict["sqnr_db"],
        sqnr_status=metric_dict["sqnr_status"],
    )


def compute_metrics(reference, quantized):
    """
    API chính thức dùng để tích hợp với TV1.

    Đầu vào:
        reference: AudioBuffer hoặc NumPy array
        quantized: AudioBuffer hoặc NumPy array

    Đầu ra:
        Metrics(
            overall=ChannelMetrics(...),
            channels=(ChannelMetrics(...), ...)
        )

    overall:
        Tính trên toàn bộ mẫu và kênh.

    channels:
        Tuple chứa kết quả riêng của từng kênh.
    """
    overall_dict = calculate_all_metrics(
        reference,
        quantized,
    )

    channel_dicts = calculate_channel_metrics(
        reference,
        quantized,
    )

    overall_metrics = _to_channel_metrics(
        overall_dict,
    )

    channel_metrics = tuple(
        _to_channel_metrics(item)
        for item in channel_dicts
    )

    return Metrics(
        overall=overall_metrics,
        channels=channel_metrics,
    )