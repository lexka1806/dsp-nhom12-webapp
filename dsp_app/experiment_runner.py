"""
TV2 - Experiment Runner.

Tính Metrics và xuất một CSV. Có hai đường vào:

A) Trong bộ nhớ (khớp API chung):
       run_experiment_from_results(reference_audio, quantization_results, ...)
   với reference_audio là AudioBuffer x và quantization_results là danh sách
   QuantizationResult do TV3 `quantize()` trả về.

B) File CSV do TV3 xuất:
   1) Long: bits,reference,quantized
   2) Wide: reference,quantized_4,quantized_8,quantized_12,quantized_16
   3) Single-bit: reference,quantized (phải truyền --bits B)

Chạy từ thư mục gốc:
    python -m dsp_app.experiment_runner --input data/tv3_output.csv
    python -m dsp_app.experiment_runner --input data/tv3_output.csv \
        --fs 16000 --frequency 1000 --amplitude 0.5

Cột lý thuyết 6.02*B + 1.76 (+ 20*log10(A)) chỉ có nghĩa với sine.
Chỉ truyền --amplitude khi tín hiệu là sine; nếu không, các cột lý thuyết
để trống.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from .metrics import (
    SUPPORTED_BITS,
    calculate_all_metrics,
    calculate_channel_metrics,
    theoretical_sine_sqnr_db,
)


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _finite_float(value, column, row_number):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Dữ liệu không hợp lệ ở dòng {row_number}, cột '{column}': {value!r}"
        ) from exc
    if not math.isfinite(number):
        raise ValueError(
            f"Dữ liệu ở dòng {row_number}, cột '{column}' phải hữu hạn."
        )
    return number


def _read_csv(input_file):
    path = Path(input_file)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file đầu vào: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError("CSV phải có dòng tiêu đề.")
        headers = [header.strip() for header in reader.fieldnames]
        rows = []
        for row in reader:
            cleaned = {
                key.strip(): (value.strip() if isinstance(value, str) else value)
                for key, value in row.items()
                if key is not None
            }
            if any(value not in (None, "") for value in cleaned.values()):
                rows.append(cleaned)

    if not rows:
        raise ValueError("CSV không có dữ liệu.")
    return headers, rows


def _validate_bits_list(bits):
    if not bits:
        raise ValueError("Danh sách mức bit không được rỗng.")
    normalized = []
    for bit in bits:
        if not _is_int(bit):
            raise ValueError("Mỗi mức bit phải là số nguyên.")
        bit = int(bit)
        if bit not in SUPPORTED_BITS:
            raise ValueError(f"Chỉ hỗ trợ các mức bit {SUPPORTED_BITS}.")
        if bit not in normalized:
            normalized.append(bit)
    return normalized


def _array(values, name):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or result.size == 0:
        raise ValueError(f"Cột {name} không tạo được tín hiệu 1 chiều hợp lệ.")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"Cột {name} chứa NaN hoặc Infinity.")
    return result


def load_tv3_csv(
    input_file,
    requested_bits=None,
    reference_column="reference",
    quantized_column="quantized",
):
    """
    Đọc CSV và trả về {bits: (reference_array, quantized_array)}.

    CSV runner xử lý mỗi cột là một tín hiệu mono. Module metrics vẫn hỗ trợ
    mono/stereo dạng NumPy (N,C) và AudioBuffer.
    """
    headers, rows = _read_csv(input_file)
    header_set = set(headers)
    requested = (
        _validate_bits_list(requested_bits)
        if requested_bits is not None
        else list(SUPPORTED_BITS)
    )

    # Long format: bits,reference,quantized
    if "bits" in header_set:
        required = {"bits", reference_column, quantized_column}
        missing = required - header_set
        if missing:
            raise ValueError(f"CSV long format thiếu cột: {sorted(missing)}")

        grouped = {}
        for row_number, row in enumerate(rows, start=2):
            bit_value = _finite_float(row["bits"], "bits", row_number)
            if not bit_value.is_integer():
                raise ValueError(f"bits ở dòng {row_number} phải là số nguyên.")
            bit = int(bit_value)
            if bit not in SUPPORTED_BITS:
                raise ValueError(f"bits ở dòng {row_number} không được hỗ trợ: {bit}")
            if bit not in requested:
                continue
            grouped.setdefault(bit, {"reference": [], "quantized": []})
            grouped[bit]["reference"].append(
                _finite_float(row[reference_column], reference_column, row_number)
            )
            grouped[bit]["quantized"].append(
                _finite_float(row[quantized_column], quantized_column, row_number)
            )

        data = {
            bit: (
                _array(values["reference"], "reference"),
                _array(values["quantized"], "quantized"),
            )
            for bit, values in grouped.items()
        }
        if data:
            first_bit = next(iter(data))
            first_reference = data[first_bit][0]
            for bit, (reference, _) in data.items():
                if bit != first_bit and not np.array_equal(reference, first_reference):
                    raise ValueError(
                        f"Mức {bit} bit phải dùng cùng tín hiệu gốc và thứ tự mẫu "
                        f"với mức {first_bit} bit."
                    )
        return data

    # Wide format: reference,quantized_4,...quantized_16
    wide_columns = {bit: f"quantized_{bit}" for bit in SUPPORTED_BITS}
    present = {
        bit: column for bit, column in wide_columns.items() if column in header_set
    }
    if present:
        # CSV đã là wide: không rơi xuống nhánh single-bit dù không cột nào
        # khớp --bits; các mức thiếu sẽ được run_experiment báo rõ.
        if reference_column not in header_set:
            raise ValueError(f"CSV thiếu cột '{reference_column}'.")
        selected = {
            bit: column for bit, column in present.items() if bit in requested
        }
        if not selected:
            raise ValueError(
                f"CSV wide chỉ có các mức bit {sorted(present)} "
                f"nhưng yêu cầu {requested}."
            )
        reference_values = [
            _finite_float(row[reference_column], reference_column, row_number)
            for row_number, row in enumerate(rows, start=2)
        ]
        reference = _array(reference_values, reference_column)
        result = {}
        for bit, column in selected.items():
            values = [
                _finite_float(row[column], column, row_number)
                for row_number, row in enumerate(rows, start=2)
            ]
            result[bit] = (reference, _array(values, column))
        return result

    # Single-bit format: reference,quantized
    required = {reference_column, quantized_column}
    missing = required - header_set
    if missing:
        raise ValueError(
            "Không nhận diện được định dạng CSV; thiếu cột "
            + ", ".join(sorted(missing))
        )
    if requested_bits is None or len(requested) != 1:
        raise ValueError(
            "CSV chỉ có reference,quantized nên phải truyền đúng một mức "
            "bit, ví dụ --bits 8."
        )
    reference_values, quantized_values = [], []
    for row_number, row in enumerate(rows, start=2):
        reference_values.append(
            _finite_float(row[reference_column], reference_column, row_number)
        )
        quantized_values.append(
            _finite_float(row[quantized_column], quantized_column, row_number)
        )
    return {
        requested[0]: (
            _array(reference_values, reference_column),
            _array(quantized_values, quantized_column),
        )
    }


def _validate_run_params(bits, sample_rate, frequency_hz, amplitude):
    if not _is_int(bits) or int(bits) not in SUPPORTED_BITS:
        raise ValueError(f"bits phải thuộc {SUPPORTED_BITS}.")
    if not _is_number(sample_rate) or not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate phải là số dương hữu hạn.")
    if frequency_hz is not None:
        if (
            not _is_number(frequency_hz)
            or not math.isfinite(frequency_hz)
            or frequency_hz <= 0
            or frequency_hz >= sample_rate / 2
        ):
            raise ValueError("frequency_hz phải thỏa mãn 0 < f < sample_rate/2.")
    if amplitude is not None:
        if (
            not _is_number(amplitude)
            or not math.isfinite(amplitude)
            or amplitude <= 0
            or amplitude > 1
        ):
            raise ValueError("amplitude phải thỏa mãn 0 < A <= 1 (so với full-scale).")


def _theory_pair(bits, amplitude, measured):
    """(theoretical, measured - theoretical); rỗng nếu không phải sine."""
    if amplitude is None:
        return None, None
    theoretical = theoretical_sine_sqnr_db(bits, amplitude)
    difference = (
        measured - theoretical
        if measured is not None and math.isfinite(measured)
        else None
    )
    return theoretical, difference


def evaluate_tv3_signal(
    reference_signal,
    quantized_signal,
    bits,
    sample_rate,
    frequency_hz=None,
    source="TV3",
    amplitude=None,
):
    """
    Đánh giá một cặp tín hiệu (mảng thô hoặc AudioBuffer) -> dòng 'overall'.

    amplitude: biên độ đỉnh của sine so với full-scale (0 < A <= 1). Để None
    nếu tín hiệu không phải sine; khi đó cột lý thuyết để trống.
    """
    _validate_run_params(bits, sample_rate, frequency_hz, amplitude)
    bits = int(bits)

    overall = calculate_all_metrics(reference_signal, quantized_signal)
    measured = overall["sqnr_db"]
    theoretical, difference = _theory_pair(bits, amplitude, measured)

    return {
        "source": source,
        "bits": bits,
        "sample_rate_hz": sample_rate,
        "frequency_hz": frequency_hz,
        "amplitude": amplitude,
        "samples": overall["samples"],
        "channels": overall["channels"],
        "scope": "overall",
        "channel": "",
        "signal_power": overall["signal_power"],
        "noise_power": overall["noise_power"],
        "mse": overall["mse"],
        "sqnr_db": measured,
        "sqnr_status": overall["sqnr_status"],
        "theoretical_sine_sqnr_db": theoretical,
        "sqnr_minus_theory_db": difference,
        "mean_error": overall["mean_error"],
        "rms_error": overall["rms_error"],
        "peak_error": overall["peak_error"],
    }


def _result_rows(
    reference,
    quantized,
    bits,
    sample_rate,
    frequency_hz,
    source,
    amplitude=None,
):
    overall = evaluate_tv3_signal(
        reference, quantized, bits, sample_rate, frequency_hz, source, amplitude
    )
    rows = [overall]

    # Mono: dòng overall đã đủ, không ghi thêm dòng kênh trùng lặp.
    if overall["channels"] == 1:
        return rows

    for channel_metrics in calculate_channel_metrics(reference, quantized):
        measured = channel_metrics["sqnr_db"]
        theoretical, difference = _theory_pair(int(bits), amplitude, measured)
        rows.append({
            "source": source,
            "bits": int(bits),
            "sample_rate_hz": sample_rate,
            "frequency_hz": frequency_hz,
            "amplitude": amplitude,
            "samples": channel_metrics["samples"],
            "channels": 1,
            "scope": "channel",
            "channel": channel_metrics["channel"],
            "signal_power": channel_metrics["signal_power"],
            "noise_power": channel_metrics["noise_power"],
            "mse": channel_metrics["mse"],
            "sqnr_db": measured,
            "sqnr_status": channel_metrics["sqnr_status"],
            "theoretical_sine_sqnr_db": theoretical,
            "sqnr_minus_theory_db": difference,
            "mean_error": channel_metrics["mean_error"],
            "rms_error": channel_metrics["rms_error"],
            "peak_error": channel_metrics["peak_error"],
        })
    return rows


def save_results_csv(results, output_file):
    """Ghi tất cả mức bit vào một file CSV."""
    if not results:
        raise ValueError("Không có kết quả để xuất.")
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys())

    with output_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {}
            for key, value in result.items():
                if value is None:
                    row[key] = ""
                elif isinstance(value, float) and math.isinf(value):
                    row[key] = "Infinity" if value > 0 else "-Infinity"
                else:
                    row[key] = value
            writer.writerow(row)
    print(f"Đã xuất kết quả: {output_path}")


def _print_overall(overall):
    sqnr = overall["sqnr_db"]
    sqnr_text = "n/a" if sqnr is None else f"{sqnr:.4f} dB"
    print(
        f"{overall['bits']:2d}-bit | MSE={overall['mse']:.8g} | "
        f"SQNR={sqnr_text} | status={overall['sqnr_status']}"
    )


def run_experiment_from_results(
    reference_audio,
    quantization_results,
    frequency_hz=None,
    amplitude=None,
    output_file="results/experiment_results.csv",
    source="TV3",
):
    """
    Đường trong bộ nhớ theo API chung.

    reference_audio: AudioBuffer x (có .samples, .sample_rate).
    quantization_results: danh sách QuantizationResult (có .audio, .bits).
    TV2 đo giữa x và quantization.audio (y).
    """
    sample_rate = getattr(reference_audio, "sample_rate", None)
    if sample_rate is None:
        raise ValueError("reference_audio phải có thuộc tính sample_rate.")
    if not quantization_results:
        raise ValueError("Danh sách quantization_results không được rỗng.")

    all_rows = []
    seen_bits = set()
    for quantization in quantization_results:
        if quantization.bits in seen_bits:
            raise ValueError(f"Trùng kết quả cho mức {quantization.bits} bit.")
        seen_bits.add(quantization.bits)
        for attribute in ("source_id", "source_subtype"):
            expected = getattr(reference_audio, attribute, None)
            if expected is not None and getattr(quantization.audio, attribute, None) != expected:
                raise ValueError(f"Mức {quantization.bits} bit phải giữ nguyên {attribute} của tín hiệu gốc.")
        rows = _result_rows(
            reference_audio,
            quantization.audio,
            quantization.bits,
            sample_rate,
            frequency_hz,
            source,
            amplitude,
        )
        all_rows.extend(rows)
        _print_overall(rows[0])

    save_results_csv(all_rows, output_file)
    return all_rows


def run_experiment(
    input_file,
    bits=None,
    sample_rate=16000,
    frequency_hz=None,
    output_file="results/experiment_results.csv",
    reference_column="reference",
    quantized_column="quantized",
    amplitude=None,
):
    """Chạy các mức bit yêu cầu từ CSV; mặc định 4, 8, 12, 16 bit."""
    requested = _validate_bits_list(
        list(SUPPORTED_BITS) if bits is None else list(bits)
    )
    data = load_tv3_csv(
        input_file,
        requested_bits=requested,
        reference_column=reference_column,
        quantized_column=quantized_column,
    )

    missing = [bit for bit in requested if bit not in data]
    if missing:
        raise ValueError(
            "CSV TV3 thiếu dữ liệu cho các mức bit: "
            + ", ".join(map(str, missing))
        )

    all_rows = []
    for bit in requested:
        reference, quantized = data[bit]
        rows = _result_rows(
            reference,
            quantized,
            bit,
            sample_rate,
            frequency_hz,
            str(input_file),
            amplitude,
        )
        all_rows.extend(rows)
        _print_overall(rows[0])

    save_results_csv(all_rows, output_file)
    return all_rows


def main():
    parser = argparse.ArgumentParser(
        description="TV2: đo MSE, Power và SQNR từ dữ liệu TV3."
    )
    parser.add_argument("--input", required=True, help="CSV đầu vào từ TV3.")
    parser.add_argument(
        "--bits",
        type=int,
        nargs="+",
        choices=SUPPORTED_BITS,
        default=None,
        help="Mức bit cần chạy; mặc định 4 8 12 16.",
    )
    parser.add_argument("--fs", type=float, default=16000, help="Tần số lấy mẫu (Hz).")
    parser.add_argument("--frequency", type=float, default=None, help="Tần số tín hiệu (Hz).")
    parser.add_argument(
        "--amplitude",
        type=float,
        default=None,
        help="Biên độ đỉnh của sine so với full-scale (0 < A <= 1). "
        "Bỏ trống nếu không phải sine: cột lý thuyết sẽ để trống.",
    )
    parser.add_argument(
        "--output",
        default="results/experiment_results.csv",
        help="CSV kết quả.",
    )
    parser.add_argument("--reference-column", default="reference")
    parser.add_argument("--quantized-column", default="quantized")
    args = parser.parse_args()

    run_experiment(
        input_file=args.input,
        bits=args.bits,
        sample_rate=args.fs,
        frequency_hz=args.frequency,
        output_file=args.output,
        reference_column=args.reference_column,
        quantized_column=args.quantized_column,
        amplitude=args.amplitude,
    )


if __name__ == "__main__":
    main()
