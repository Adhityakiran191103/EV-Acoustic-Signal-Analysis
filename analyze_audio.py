"""Exploratory EV-style acoustic signal analysis.

This is a signal-processing demonstration, not a validated EV diagnostic model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import stft


def load_wav(path: Path) -> tuple[int, np.ndarray]:
    sample_rate, audio = wavfile.read(path)
    if audio.ndim == 2:
        audio = audio.astype(np.float64).mean(axis=1)
    else:
        audio = audio.astype(np.float64)
    if np.issubdtype(audio.dtype, np.integer):
        pass
    # Normalize integer PCM or floating-point audio to a comparable range.
    peak = np.max(np.abs(audio)) if audio.size else 0.0
    if peak == 0:
        raise ValueError("The WAV file is empty or silent.")
    audio = audio / peak
    return int(sample_rate), audio


def extract_features(segment: np.ndarray, sample_rate: int) -> dict[str, float]:
    segment = np.asarray(segment, dtype=float)
    if segment.size == 0:
        raise ValueError("Cannot extract features from an empty segment.")
    windowed = segment * np.hanning(segment.size)
    spectrum = np.abs(np.fft.rfft(windowed))
    frequencies = np.fft.rfftfreq(segment.size, d=1 / sample_rate)
    if spectrum.size > 1:
        spectrum[0] = 0  # Ignore DC offset when finding spectral descriptors.
    total = spectrum.sum() + 1e-12
    centroid = float(np.sum(frequencies * spectrum) / total)
    bandwidth = float(np.sqrt(np.sum(((frequencies - centroid) ** 2) * spectrum) / total))
    dominant = float(frequencies[int(np.argmax(spectrum))]) if spectrum.size else 0.0
    rms = float(np.sqrt(np.mean(segment ** 2)))
    return {
        "dominant_frequency_hz": dominant,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "rms": rms,
    }


def analyze(audio: np.ndarray, sample_rate: int, output_dir: Path, segment_seconds: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    time = np.arange(audio.size) / sample_rate

    # Waveform
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(time, audio, linewidth=0.6)
    ax.set(title="Audio waveform", xlabel="Time (s)", ylabel="Normalized amplitude")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "waveform.png", dpi=160)
    plt.close(fig)

    # FFT spectrum
    windowed = audio * np.hanning(audio.size)
    magnitude = np.abs(np.fft.rfft(windowed))
    frequencies = np.fft.rfftfreq(audio.size, d=1 / sample_rate)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(frequencies, magnitude, linewidth=0.7)
    ax.set(title="FFT magnitude spectrum", xlabel="Frequency (Hz)", ylabel="Magnitude")
    ax.set_xlim(0, min(sample_rate / 2, 8000))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "fft_spectrum.png", dpi=160)
    plt.close(fig)

    # STFT spectrogram
    nperseg = min(2048, audio.size)
    noverlap = min(nperseg - 1, nperseg // 2)
    f, t, z = stft(audio, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    fig, ax = plt.subplots(figsize=(10, 4))
    mesh = ax.pcolormesh(t, f, 20 * np.log10(np.abs(z) + 1e-8), shading="auto", cmap="magma")
    ax.set(title="STFT spectrogram", xlabel="Time (s)", ylabel="Frequency (Hz)")
    ax.set_ylim(0, min(sample_rate / 2, 8000))
    fig.colorbar(mesh, ax=ax, label="Magnitude (dB)")
    fig.tight_layout()
    fig.savefig(output_dir / "stft_spectrogram.png", dpi=160)
    plt.close(fig)

    # Segment-level features
    samples_per_segment = max(1, int(segment_seconds * sample_rate))
    rows = []
    for index, start in enumerate(range(0, audio.size, samples_per_segment), start=1):
        segment = audio[start : start + samples_per_segment]
        if segment.size < max(32, int(0.1 * sample_rate)):
            continue
        row = extract_features(segment, sample_rate)
        row.update({
            "segment": index,
            "start_time_s": start / sample_rate,
            "end_time_s": (start + segment.size) / sample_rate,
        })
        rows.append(row)

    if not rows:
        raise ValueError("Recording is too short for segment analysis.")
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "segment_features.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(frame["segment"], frame["dominant_frequency_hz"], marker="o")
    axes[0].set_ylabel("Dominant frequency (Hz)")
    axes[0].grid(alpha=0.25)
    axes[1].plot(frame["segment"], frame["spectral_centroid_hz"], marker="o")
    axes[1].set(xlabel="Segment", ylabel="Spectral centroid (Hz)")
    axes[1].grid(alpha=0.25)
    fig.suptitle("Segment feature comparison")
    fig.tight_layout()
    fig.savefig(output_dir / "segment_comparison.png", dpi=160)
    plt.close(fig)

    print(f"Analysis complete. Outputs saved to: {output_dir.resolve()}")
    print(frame.round(2).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze an EV-style acoustic WAV recording.")
    parser.add_argument("--input", type=Path, required=True, help="Path to input WAV file.")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Output directory.")
    parser.add_argument("--segment-seconds", type=float, default=2.0, help="Segment length in seconds.")
    args = parser.parse_args()
    if args.segment_seconds <= 0:
        parser.error("--segment-seconds must be greater than zero.")
    sample_rate, audio = load_wav(args.input)
    print(f"Loaded {args.input} | sample rate: {sample_rate} Hz | duration: {audio.size/sample_rate:.2f} s")
    analyze(audio, sample_rate, args.output, args.segment_seconds)


if __name__ == "__main__":
    main()
