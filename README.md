# EV Acoustic Signal Analysis

A small Python project demonstrating an audio-analysis workflow relevant to electric-vehicle (EV) acoustic research.

## What it does
- Loads a WAV recording (or creates a clearly labelled synthetic demo recording).
- Computes an FFT spectrum and an STFT spectrogram.
- Extracts simple frequency-domain features: dominant frequency, spectral centroid, spectral bandwidth, and RMS level.
- Splits the recording into segments and compares their features.
- Saves plots and a CSV feature table in `outputs/`.

> **Data note:** The included demo is synthetic, not a real Renault or EV recording. It is designed to validate the analysis pipeline. Replace it with a properly sourced WAV recording before drawing conclusions about an actual vehicle.

## Project structure

```text
ev-acoustic-signal-analysis/
├── data/
│   └── demo_ev_like.wav
├── outputs/                 # generated plots and CSV appear here
├── src/
│   └── analyze_audio.py
├── requirements.txt
└── README.md
```

## Quick start (Windows / PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/analyze_audio.py --input data/demo_ev_like.wav
```

To analyze your own WAV file:

```powershell
python src/analyze_audio.py --input "data/my_recording.wav"
```

For best results, use an uncompressed WAV recording and note the recording conditions (vehicle state, distance, microphone, environment, and sample rate). Do not compare recordings made under different conditions as if they were controlled experiments.

## Outputs
- `outputs/waveform.png`
- `outputs/fft_spectrum.png`
- `outputs/stft_spectrogram.png`
- `outputs/segment_features.csv`
- `outputs/segment_comparison.png`

## Methods in brief
- **FFT:** estimates the signal's frequency content.
- **STFT:** computes frequency content over short overlapping windows, showing how it changes over time.
- **Spectral centroid:** frequency-weighted average; often used as a descriptor of spectral brightness.
- **Spectral bandwidth:** spread of spectral energy around the centroid.
- **Dominant frequency:** frequency with the largest non-DC magnitude.
- **RMS:** signal level descriptor.

These are exploratory descriptors, not a validated EV fault-detection or vehicle-classification model.

## Next steps
1. Add a real, permitted EV recording and document its source and conditions.
2. Compare operating states (for example, stationary vs. low-speed operation) only with controlled recordings.
3. Add repeatability checks and evaluate features across multiple recordings.
4. Consider a classifier only after collecting labelled, representative data.

## Resume wording (use only after running the project)
**EV Acoustic Signal Analysis | Python, NumPy, SciPy, Matplotlib**
Built an audio-analysis pipeline to inspect WAV recordings using FFT and STFT, visualize spectrograms, extract spectral features, and compare time-based audio segments.
