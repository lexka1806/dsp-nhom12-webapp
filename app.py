"""TV5 Dark Audio Studio - Streamlit UI connected to the team's dsp_app APIs."""

from __future__ import annotations

import csv
import hashlib
import io
import math

import numpy as np
import streamlit as st

from dsp_app.audio_io import encode_quantized_wav, encode_reference_wav, read_wav
from dsp_app.contracts import AudioBuffer, SUPPORTED_BITS
from dsp_app.metrics import theoretical_sine_sqnr_db
from dsp_app.pipeline import analyze_audio
from dsp_app.quantizer import code_to_twos_complement, to_binary_strings
from dsp_app.signal_generator import generate_sine
from dsp_app.visualization import plot_error, plot_sqnr, plot_spectra, plot_waveform


st.set_page_config(
    page_title="TV5 · Dark Audio Studio",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #e7eef8; }
    [data-testid="stSidebar"] { background: #101a2a; }
    .hero {
      padding: 1.5rem 1.7rem; border: 1px solid #26364d;
      border-radius: 18px; margin-bottom: 1.3rem;
      background: linear-gradient(120deg,#14243a,#101a2a 65%,#172c3b);
    }
    .eyebrow { color:#53dfaa; letter-spacing:.13em; font-size:.72rem; font-weight:700; }
    .hero-title { color:#f1f6ff; font-size:2.25rem; font-weight:850; margin:.25rem 0; }
    .hero-sub { color:#a9bad0; max-width:850px; }
    .stMetric { background:#111d2e; border:1px solid #26364d; padding:12px; border-radius:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

BITS = tuple(SUPPORTED_BITS)


def fmt_db(value, status):
    if status == "silent_exact":
        return "N/A (im lặng)"
    if status == "zero_error":
        return "+∞ dB"
    if status == "zero_signal":
        return "−∞ dB"
    return f"{value:.3f} dB"


def make_csv(results):
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "bits", "levels", "step", "signal_power", "noise_power",
            "mse", "sqnr_db", "sqnr_status", "theoretical_sqnr_db",
            "saturation_count", "sample_rate", "frames", "channels",
        ],
    )
    writer.writeheader()
    for bits, result in results.items():
        m = result.metrics.overall
        writer.writerow({
            "bits": bits,
            "levels": 2**bits,
            "step": result.quantization.step,
            "signal_power": m.signal_power,
            "noise_power": m.noise_power,
            "mse": m.mse,
            "sqnr_db": "" if m.sqnr_db is None else m.sqnr_db,
            "sqnr_status": m.sqnr_status,
            "theoretical_sqnr_db": theory_by_bit.get(bits, ""),
            "saturation_count": result.quantization.saturation_count,
            "sample_rate": result.reference.sample_rate,
            "frames": result.reference.samples.shape[0],
            "channels": result.reference.samples.shape[1],
        })
    return buffer.getvalue().encode("utf-8-sig")


with st.sidebar:
    st.markdown('<div class="eyebrow">DIGITAL SIGNAL PROCESSING</div><h2 style="margin:.2rem 0">🎧 TV5 AUDIO LAB</h2><span style="color:#9eb0c5">Dark Audio Studio</span>', unsafe_allow_html=True)
    st.divider()
    source_mode = st.radio("NGUỒN ÂM THANH", ["Tạo tín hiệu sin", "Tải file WAV"])
    audio = None
    source_label = ""
    sine_amplitude = None

    if source_mode == "Tạo tín hiệu sin":
        with st.form("sine_source_form"):
            fs = st.selectbox("Tần số lấy mẫu (Hz)", [8000, 16000, 44100, 48000, 96000], index=3)
            duration = st.number_input("Thời lượng (giây)", min_value=0.001, max_value=30.0, value=1.0, step=0.1)
            frequency = st.number_input("Tần số sin (Hz)", min_value=0.1, max_value=float(fs / 2 - 0.1), value=min(997.0, fs / 2 - 0.1), step=1.0)
            sine_amplitude = st.number_input("Biên độ", min_value=0.001, max_value=1.0, value=0.9, step=0.05)
            phase = st.number_input("Pha (rad)", min_value=-100.0, max_value=100.0, value=0.123, step=0.01)
            make_sine = st.form_submit_button("TẠO TÍN HIỆU", use_container_width=True)
        if make_sine or "active_sine" not in st.session_state:
            st.session_state["active_sine"] = {
                "sample_rate": int(fs), "duration_s": float(duration),
                "frequency_hz": float(frequency), "amplitude": float(sine_amplitude),
                "phase_rad": float(phase),
            }
        try:
            cfg = st.session_state["active_sine"]
            audio = generate_sine(**cfg)
            sine_amplitude = cfg["amplitude"]
            source_label = (
                f"Sin {cfg['frequency_hz']:g} Hz · Fs {cfg['sample_rate']} Hz · "
                f"A={cfg['amplitude']:g}"
            )
        except Exception as exc:
            st.error(f"Không tạo được tín hiệu: {exc}")
    else:
        uploaded = st.file_uploader("IMPORT WAV AUDIO", type=["wav"])
        if uploaded is not None:
            try:
                audio = read_wav(uploaded.getvalue())
                source_label = uploaded.name
            except Exception as exc:
                # A failed upload invalidates any previously analyzed result.
                # The user must explicitly analyze again after selecting a valid WAV.
                st.session_state.pop("analysis_results", None)
                st.error(f"Không thể đọc WAV: {exc}")

    st.divider()
    st.caption("Quantizer: Mid-tread · 4 / 8 / 12 / 16 bit")
    st.caption("TV5 · DSP quantization analyzer")


st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">AUDIO ENGINEERING / TV5</div>
      <div class="hero-title">Dark Audio Studio</div>
      <div class="hero-sub">Khảo sát ảnh hưởng của độ phân giải bit đến sai số lượng tử,
      dạng sóng, phổ tần số và tỷ số SQNR. Giao diện gọi trực tiếp các module DSP
      của nhóm trong <code>dsp_app</code>.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if audio is None:
    st.info("Chọn tạo tín hiệu sin hoặc tải file WAV ở thanh bên trái để bắt đầu.")
    st.stop()

source_key = hashlib.sha256(
    audio.samples.tobytes() + repr((audio.sample_rate, audio.source_id)).encode()
).hexdigest()
if st.session_state.get("source_key") != source_key:
    st.session_state["source_key"] = source_key
    st.session_state.pop("analysis_results", None)

frames, channels = audio.samples.shape
duration_s = frames / audio.sample_rate
c1, c2, c3, c4 = st.columns(4)
c1.metric("SAMPLE RATE", f"{audio.sample_rate:,} Hz")
c2.metric("DURATION", f"{duration_s:.4f} s")
c3.metric("CHANNELS", "MONO" if channels == 1 else "STEREO")
c4.metric("FRAMES", f"{frames:,}")
st.caption(f"Nguồn: **{source_label}** · {frames:,} frames × {channels} channel(s)")

if st.button("▶ PHÂN TÍCH ĐẦY ĐỦ 4 MỨC BIT", type="primary", use_container_width=True):
    with st.spinner("Đang chạy pipeline TV1 → TV3 → TV2..."):
        try:
            st.session_state["analysis_results"] = {
                bits: analyze_audio(audio, bits) for bits in BITS
            }
            st.success("Phân tích hoàn tất.")
        except Exception as exc:
            st.session_state.pop("analysis_results", None)
            st.error(f"Pipeline không hoàn tất: {type(exc).__name__}: {exc}")

if "analysis_results" not in st.session_state:
    st.warning("Chưa có kết quả. Nhấn nút phân tích để chạy pipeline.")
    st.stop()

results = st.session_state["analysis_results"]
# Theoretical sine value is only a reference curve; for uploaded audio it is not
# presented as an exact prediction of the measured SQNR.
theory_by_bit = {}
if source_mode == "Tạo tín hiệu sin" and sine_amplitude is not None:
    theory_by_bit = {
        bits: theoretical_sine_sqnr_db(bits, amplitude=float(sine_amplitude))
        for bits in BITS
    }

page = st.radio(
    "WORKSPACE",
    ["Overview", "Quantization Lab", "SQNR Comparison", "Export Center"],
    horizontal=True,
)

if page == "Overview":
    st.subheader("Tổng quan lượng tử hóa")
    metric_cols = st.columns(4)
    for col, bits in zip(metric_cols, BITS):
        metric = results[bits].metrics.overall
        col.metric(f"{bits}-BIT SQNR", fmt_db(metric.sqnr_db, metric.sqnr_status))
    sqnr_fig = plot_sqnr(
        list(results.values()),
        theory_db=theory_by_bit or None,
        theory_note="Lý thuyết sin theo biên độ đã chọn",
    )
    st.pyplot(sqnr_fig, use_container_width=True)
    rows = []
    for bits, result in results.items():
        m = result.metrics.overall
        rows.append({
            "Độ phân giải": f"{bits}-bit",
            "Số mức": 2**bits,
            "Bước Δ": result.quantization.step,
            "MSE": m.mse,
            "SQNR": fmt_db(m.sqnr_db, m.sqnr_status),
            "Saturation": result.quantization.saturation_count,
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

elif page == "Quantization Lab":
    st.subheader("Quantization Lab")
    selected_bits = st.select_slider("Chọn độ phân giải", options=list(BITS), value=8)
    channel = st.selectbox(
        "Kênh phân tích",
        options=list(range(channels)),
        format_func=lambda index: "Left / Mono" if index == 0 else "Right",
    )
    result = results[selected_bits]
    left, right = st.columns(2)
    with left:
        st.pyplot(plot_waveform(result, channel=channel, duration_s=min(0.02, duration_s)), use_container_width=True)
    with right:
        st.pyplot(plot_error(result, channel=channel, duration_s=min(0.02, duration_s)), use_container_width=True)

    m = result.metrics.overall
    a, b, c, d = st.columns(4)
    a.metric("MSE", f"{m.mse:.8g}")
    b.metric("Signal power", f"{m.signal_power:.8g}")
    c.metric("Noise power", f"{m.noise_power:.8g}")
    d.metric("SQNR", fmt_db(m.sqnr_db, m.sqnr_status))

    if frames >= 4:
        st.markdown("**Phổ tần số – FFT Hann**")
        st.pyplot(plot_spectra(result, channel=channel), use_container_width=True)
    else:
        st.warning("FFT cần tối thiểu 4 mẫu. Các chức năng đo lường và xuất WAV vẫn sử dụng được.")

    st.markdown("**Mã lượng tử và biểu diễn bù 2 (tối đa 24 mẫu đầu)**")
    count = min(24, frames)
    signed_codes = result.quantization.codes[:count, channel]
    unsigned_codes = code_to_twos_complement(signed_codes, selected_bits)
    binary_codes = to_binary_strings(unsigned_codes, selected_bits)
    code_rows = []
    for index in range(count):
        x_value = audio.samples[index, channel]
        y_value = result.quantization.audio.samples[index, channel]
        code_rows.append({
            "n": index,
            "x[n]": x_value,
            "Code signed": int(signed_codes[index]),
            "Bù 2": binary_codes[index],
            "y[n]": y_value,
            "e[n] = x-y": x_value - y_value,
        })
    st.dataframe(code_rows, use_container_width=True, hide_index=True)

elif page == "SQNR Comparison":
    st.subheader("So sánh SQNR và MSE")
    st.pyplot(
        plot_sqnr(
            list(results.values()),
            theory_db=theory_by_bit or None,
            theory_note="SQNR lý thuyết của sin",
        ),
        use_container_width=True,
    )
    rows = []
    for bits, result in results.items():
        m = result.metrics.overall
        rows.append({
            "Bit": bits,
            "Levels": 2**bits,
            "Signal power": m.signal_power,
            "Noise power": m.noise_power,
            "MSE": m.mse,
            "SQNR (dB)": fmt_db(m.sqnr_db, m.sqnr_status),
            "SQNR status": m.sqnr_status,
            "Lý thuyết sin (dB)": theory_by_bit.get(bits, "—"),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.caption("SQNR lý thuyết chỉ là đường tham chiếu cho sóng sin lý tưởng; không phải dự đoán chính xác cho mọi file WAV.")

elif page == "Export Center":
    st.subheader("Nghe và xuất âm thanh")
    reference_wav = encode_reference_wav(audio)
    st.markdown("**Tín hiệu tham chiếu (PCM16 để nghe/chia sẻ)**")
    st.audio(reference_wav, format="audio/wav")
    st.download_button(
        "⬇ Tải WAV gốc PCM16",
        data=reference_wav,
        file_name="tv5_reference_pcm16.wav",
        mime="audio/wav",
    )
    st.divider()
    for bits, result in results.items():
        quantized_wav = encode_quantized_wav(result.quantization)
        m = result.metrics.overall
        st.markdown(f"**{bits}-bit · {fmt_db(m.sqnr_db, m.sqnr_status)}**")
        col1, col2, col3 = st.columns(3)
        col1.metric("MSE", f"{m.mse:.8g}")
        col2.metric("Saturation", f"{result.quantization.saturation_count}")
        col3.metric("Step Δ", f"{result.quantization.step:.8g}")
        st.audio(quantized_wav, format="audio/wav")
        st.download_button(
            f"⬇ Tải WAV lượng tử {bits}-bit",
            data=quantized_wav,
            file_name=f"tv5_quantized_{bits}bit.wav",
            mime="audio/wav",
            key=f"wav_{bits}_{source_key[:10]}",
        )
    st.download_button(
        "⬇ Tải bảng so sánh CSV",
        data=make_csv(results),
        file_name="tv5_sqnr_comparison.csv",
        mime="text/csv",
    )

st.markdown(
    '<div style="text-align:center;color:#71839b;padding:28px 0 8px;font-size:11px">'
    'TV5 · DARK AUDIO STUDIO · DSP QUANTIZATION ANALYZER</div>',
    unsafe_allow_html=True,
)
