"""TV3 sine generation with float64 samples and reproducible source metadata."""

from hashlib import sha256
from math import isfinite
from numbers import Real

import numpy as np

from .contracts import AudioBuffer
from .errors import ValidationError


def generate_sine(
    *,
    sample_rate: int,
    duration_s: float,
    frequency_hz: float,
    amplitude: float = 0.9,
    phase_rad: float = 0.123,
) -> AudioBuffer:
    """Generate mono samples directly in float64, with no PCM conversion."""
    if type(sample_rate) is not int or not 8_000 <= sample_rate <= 96_000:
        raise ValidationError("sample_rate phải là số nguyên từ 8000 đến 96000 Hz")
    for name, value in (
        ("duration_s", duration_s), ("frequency_hz", frequency_hz),
        ("amplitude", amplitude), ("phase_rad", phase_rad),
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValidationError(f"{name} phải là số hữu hạn")
    if not 0 < frequency_hz < sample_rate / 2:
        raise ValidationError("frequency_hz phải lớn hơn 0 và nhỏ hơn tần số Nyquist")
    if not 0 < amplitude <= 1:
        raise ValidationError("amplitude phải thuộc khoảng (0, 1]")

    exact_frames = duration_s * sample_rate
    if not isfinite(exact_frames) or exact_frames <= 0:
        raise ValidationError("duration_s phải tạo được ít nhất một mẫu")
    frames = round(exact_frames)
    if frames < 1:
        raise ValidationError("duration_s phải tạo được ít nhất một mẫu")
    time = np.arange(frames, dtype=np.float64) / sample_rate
    samples = float(amplitude) * np.sin(2 * np.pi * float(frequency_hz) * time + float(phase_rad))
    config = (sample_rate, frames, float(frequency_hz), float(amplitude), float(phase_rad))
    source_id = sha256(repr(config).encode("ascii")).hexdigest()
    return AudioBuffer(samples[:, None], sample_rate, source_id, "GENERATED_FLOAT64")
