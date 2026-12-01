"""One-sided amplitude spectra for the project's audio data."""

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal.windows import hann

from .contracts import AudioBuffer, Spectrum, validate_audio
from .errors import ValidationError


def compute_spectrum(audio: AudioBuffer, *, channel: int = 0) -> Spectrum:
    """Return peak amplitude in dBFS using a periodic Hann window."""
    validate_audio(audio)
    frames, channels = audio.samples.shape
    if type(channel) is not int or not 0 <= channel < channels:
        raise ValidationError("channel phải là chỉ số của một kênh hợp lệ")
    if frames < 4:
        raise ValidationError("Tín hiệu quá ngắn để tính FFT (cần ít nhất 4 mẫu)")

    window = hann(frames, sym=False)
    amplitudes = np.abs(rfft(audio.samples[:, channel] * window)) / window.sum()
    # DC and the Nyquist bin (only present for even frames) have no mirror bin.
    amplitudes[1 : -1 if frames % 2 == 0 else None] *= 2
    return Spectrum(
        frequency_hz=rfftfreq(frames, 1 / audio.sample_rate),
        amplitude_dbfs=20 * np.log10(np.maximum(amplitudes, 1e-12)),
        channel=channel,
        n_fft=frames,
        window="hann",
    )
