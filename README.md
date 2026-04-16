# librispeech-dsp

A from-scratch speech processing pipeline in C, built on LibriSpeech data.

The project makes the classical DSP and statistical signal processing steps
explicit and auditable — from raw FLAC samples to enhanced speech and MFCC
features — without hiding behind high-level audio frameworks.

This project helped me practice:

* audio I/O in C
* framing and windowing
* FFT implementation
* STFT and spectral analysis
* voice activity detection
* noise PSD estimation
* Wiener filtering
* mel filterbanks and MFCCs
* designing a small but structured DSP codebase

## Why I Built This
In many audio projects, a lot of the signal processing is hidden inside libraries. That is useful in practice, but for learning, I wanted something more explicit.

So in this project, I tried to build a pipeline where the signal path is visible and auditable from start to finish:

* read audio samples
* split them into frames
* transform them into the frequency domain
* estimate speech and noise characteristics
* enhance the noisy signal
* extract speech features such as MFCCs

What This Project Shows
This repository is mainly about learning and demonstrating core DSP ideas.

It shows:

* how short-time processing works
* how FFT-based analysis is used in speech
* how speech enhancement can be built from spectral estimates
* how VAD and noise tracking interact
* how MFCC features are computed step by step
* how to organize a DSP project in C without relying too much on external tools 

I also tried to keep the modules separated in a way that makes the signal flow easier to follow.

---
## Signal Chains

**Enhancement pipeline**

```
FLAC
 └─ io.c ──► AudioBuffer
              └─ framing.c ──► Frames (windowed)
                               └─ fft.c ──► ComplexSpectrogram
                                            ├─ spectral.c ──► PowerSpectrogram
                                            │                  ├─ vad.c ──► VadResult
                                            │                  └─ noise_psd.c ──► NoisePsdEstimate
                                            └─ wiener.c ──► GainMatrix
                                                            └─ spectral.c (ISTFT) ──► WAV
```

**Feature extraction pipeline**

```
Frames ──► fft.c ──► PowerSpectrogram
                      └─ filterbank.c ──► LogMel
                                          └─ mfcc.c ──► MFCC + CMVN
```
 
---

## Modules

| Header | Source | Responsibility |
|---|---|---|
| `include/io.h` | `src/io.c` | FLAC/WAV I/O, `AudioBuffer` lifecycle |
| `include/framing.h` | `src/framing.c` | Overlap-add framing, Hann/Hamming windows |
| `include/fft.h` | `src/fft.c` | Radix-2 Cooley-Tukey FFT, `FftPlan`, one-sided power spectrum |
| `include/spectral.h` | `src/spectral.c` | Complex STFT, Welch PSD, Wiener/SS gain, ISTFT overlap-add |
| `include/vad.h` | `src/vad.c` | Adaptive RMS + ZCR VAD, confusion matrix evaluation |
| `include/noise_psd.h` | `src/noise_psd.c` | Recursive noise PSD tracker with asymmetric EMA |
| `include/wiener.h` | `src/wiener.c` | Per-frame MMSE Wiener gain from noise PSD track |
| `include/filterbank.h` | `src/filterbank.c` | Mel filterbank projection, log compression |
| `include/mfcc.h` | `src/mfcc.c` | DCT-II, MFCC, cepstral mean/variance normalisation |
 
---

## Algorithm Notes

### FFT (`fft.c`)

Radix-2 Cooley-Tukey in-place complex FFT. Twiddle factors and bit-reversal
permutation are pre-computed once into an `FftPlan` and reused across all
frames. Frame size must be a power of two.

Zero-padding is supported: `fft_real_forward` accepts `input_length <= fft_size`
and pads the remainder with zeros.

### Welch PSD (`spectral.c`)

Averaged periodogram across overlapping windowed frames.
The mean is normalised by the window power mean
`(1/N) Σ w²[n]` to correct for the amplitude bias introduced by any
non-rectangular analysis window.

Kahan compensated summation is used for the per-bin accumulation.


### VAD (`vad.c`)

Two-feature adaptive detector.

Primary decision: frame RMS relative to an adaptive noise floor, expressed
as SNR in dB.

```
SNR(t) = 20 · log10( RMS(t) / noise_floor(t) )
speech  = SNR(t) >= snr_threshold_db
```

Secondary unvoiced-speech support path (optional): high ZCR with moderate
RMS catches fricatives (`/s/`, `/f/`, `/ʃ/`) that the SNR path may miss.

Noise floor is updated with an EMA on non-speech frames and a slow
downward relaxation on speech frames where RMS falls unexpectedly below
the current estimate.

A post-processing hangover extends active speech regions by `hangover_frames`
to prevent mid-utterance dropouts.



### Noise PSD Tracking (`noise_psd.c`)

Recursive asymmetric EMA tracker.

On non-speech frames, the estimate follows the observed power spectrum at
rate `non_speech_alpha`:

```
N(k, t) = α_ns · N(k, t-1)  +  (1 − α_ns) · |Y(k, t)|²
```

On speech frames, only downward relaxation is permitted to prevent noise
overestimation from leaking speech power into the estimate:

```
N(k, t) = α_s · N(k, t-1)  +  (1 − α_s) · |Y(k, t)|²   if |Y(k,t)|² < N(k,t-1)
N(k, t) = N(k, t-1)                                       otherwise
```

The bootstrap selects the quietest frames from the first `init_frames` using
a two-pass mean filter, with a fallback to the full bootstrap region if no
non-speech frames are found.



### Wiener Gain (`wiener.c`)

Per-frame, per-bin MMSE gain computed from the noisy power spectrum and the
tracked noise PSD.

Posterior SNR:
```
γ(k, t) = |Y(k, t)|² / N(k, t)
```

A priori SNR (single-frame approximation):
```
ξ(k, t) = max(γ(k, t) − 1,  0)
```

Wiener gain:
```
G(k, t) = ξ(k, t) / (1 + ξ(k, t))
```

The gain is applied to the full complex STFT with conjugate symmetry mirroring
so that phase is preserved and the ISTFT reconstructs a real-valued signal.

The decision-directed estimator (Ephraim-Malah, 1984) — which recursively
combines G²(k, t-1)·γ(k, t-1) with the current single-frame estimate — is
not yet implemented. The current form corresponds to α = 0 in the
decision-directed update rule.



### MFCC (`mfcc.c`)

Standard ASR front-end:

1. Mel filterbank projection from the one-sided power spectrum.
2. Natural log compression.
3. DCT-II across the log-mel energies.
4. Cepstral mean and variance normalisation (CMVN) per utterance.


---

## Build

**Dependencies**

| Library | Purpose | Version |
|---|---|---|
| [libFLAC](https://xiph.org/flac/) | FLAC decoding | ≥ 1.3 |
| CMake | Build system | ≥ 3.14 |
| C99 compiler | gcc / clang | — |

No FFT library is used. The FFT is implemented from scratch in `fft.c`.

**Build steps**

```bash
cmake -S native -B native/build
cmake --build native/build -j
```

**Targets**

| Target | Description |
|---|---|
| `librispeech_analysis` | FLAC read + framing demo |
| `feature_smoke` | Synthetic signal → STFT → mel → MFCC smoke test |
 
---

---

## Data Layout

Expected LibriSpeech root: `data/librispeech/LibriSpeech`

```
data/librispeech/LibriSpeech/
  dev-clean/
    2428/83699/
      2428-83699-0000.flac
      2428-83699.trans.txt
```

Audio is 16 kHz, 16-bit mono FLAC. Transcripts are plain text.
The native pipeline reads `.flac` and writes processed output as `.wav`.
 
---

## Known Limitations

- **Decision-directed Wiener not yet implemented.** The current gain uses
  the single-frame a priori SNR estimate (α = 0 in Ephraim-Malah). This
  can produce residual musical noise on low-SNR frames.

- **Fixed frame size must be a power of two.** The FFT requires this.
  Non-power-of-two sizes would require a mixed-radix implementation.

- **No real-input FFT optimisation.** The real-input forward FFT packs
  samples into a full complex buffer and runs an N-point complex FFT.
  The half-size real packing trick (2× throughput) is not yet implemented.

- **Single-channel only.** Stereo or multi-channel input is not supported.

- **VAD threshold is not loudness-normalised.** Files should be at a
  consistent RMS level (e.g. −23 LUFS) for the default config to transfer
  across different recordings without retuning.

---

 
## Future Work
 
Some next steps I would like to explore:
 
- Implement decision-directed Wiener filtering with recursive a priori SNR
- Optimise the real-input FFT path using the half-size packing approach
- Benchmark the FFT and STFT stages and profile against a reference such as FFTW
- Add reconstruction tests to verify STFT → ISTFT round-trip fidelity
- Compare Wiener filtering output against spectral subtraction and Log-MMSE
  gain functions perceptually
- Add a Python notebook to visualise spectrograms, VAD decisions, noise PSD
  tracks, and MFCC features alongside the C outputs
---
 
## A Note on Scope
 
This project is not intended to compete with mature audio toolkits such as
WebRTC APM or libspeexdsp. It is a learning-focused DSP project whose value
lies in making every processing step explicit and auditable.
 
The most valuable part for me was connecting the theory from DSP and
Statistical Signal Processing coursework to real code running on real audio
data — and being able to inspect, debug, and reason about every stage of that
pipeline from first principles.
