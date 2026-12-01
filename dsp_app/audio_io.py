"""Read WAV without mixing channels and export exact PCM16 simulation levels."""

from hashlib import sha256
from io import BytesIO
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np
import soundfile as sf

from .contracts import AudioBuffer, QuantizationResult, validate_audio, validate_quantization
from .errors import AudioIOError, ValidationError
from .quantizer import quantize


def read_wav(
    source: Path | bytes, *, max_bytes: int = 25 * 1024**2, max_duration_s: float = 30.0,
) -> AudioBuffer:
    """Decode mono or stereo WAV to float64 (frames, channels) at the source rate."""
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValidationError("max_bytes phải là số nguyên dương")
    if (isinstance(max_duration_s, bool) or not isinstance(max_duration_s, Real)
            or not isfinite(max_duration_s) or max_duration_s <= 0):
        raise ValidationError("max_duration_s phải là số dương hữu hạn")

    if isinstance(source, bytes):
        payload = source
    elif isinstance(source, Path):
        try:
            with source.open("rb") as stream:
                payload = stream.read(max_bytes + 1)
        except OSError as exc:
            raise AudioIOError("Không đọc được tệp WAV") from exc
    else:
        raise TypeError("source must be a Path or WAV bytes")
    if not payload:
        raise AudioIOError("Tệp WAV rỗng")
    if len(payload) > max_bytes:
        raise ValidationError(f"Tệp WAV vượt giới hạn {max_bytes} byte")
    container = payload[:4]
    if container in (b"RIFF", b"RIFX") and len(payload) >= 12:
        byte_order = "little" if container == b"RIFF" else "big"
        if int.from_bytes(payload[4:8], byte_order) + 8 > len(payload):
            raise AudioIOError("Tệp WAV thiếu dữ liệu so với header")

    try:
        with sf.SoundFile(BytesIO(payload)) as wav:
            if wav.format not in ("WAV", "WAVEX") or wav.subtype not in ("PCM_16", "PCM_24", "FLOAT"):
                raise AudioIOError("Chỉ hỗ trợ WAV PCM16, PCM24 hoặc IEEE FLOAT")
            frames, sample_rate, subtype = wav.frames, wav.samplerate, wav.subtype
            if frames < 1:
                raise AudioIOError("Tệp WAV không có mẫu âm thanh")
            if wav.channels not in (1, 2) or not 8_000 <= sample_rate <= 96_000:
                raise ValidationError("WAV cần 1 hoặc 2 kênh và tần số lấy mẫu từ 8000 đến 96000 Hz")
            if frames / sample_rate > max_duration_s:
                raise ValidationError(f"WAV dài quá {max_duration_s:g} giây")
            samples = wav.read(frames, dtype="float64", always_2d=True)
            if samples.shape != (frames, wav.channels):
                raise AudioIOError("WAV thiếu mẫu so với header")
    except (OSError, sf.SoundFileError) as exc:
        raise AudioIOError("Không giải mã được tệp WAV") from exc

    audio = AudioBuffer(samples, sample_rate, sha256(payload).hexdigest(), subtype)
    validate_audio(audio)
    return audio


def encode_quantized_wav(result: QuantizationResult) -> bytes:
    """Store signed quantizer codes exactly in a PCM16 WAV container."""
    validate_quantization(result)
    pcm = (result.codes * 2**(16 - result.bits)).astype(np.int16)
    destination = BytesIO()
    try:
        sf.write(destination, pcm, result.audio.sample_rate, format="WAV", subtype="PCM_16")
    except (OSError, sf.SoundFileError) as exc:
        raise AudioIOError("Không mã hóa được WAV PCM16") from exc
    return destination.getvalue()


def encode_reference_wav(audio: AudioBuffer) -> bytes:
    """Encode a PCM16 copy for listening while preserving the float reference."""
    return encode_quantized_wav(quantize(audio, 16))
