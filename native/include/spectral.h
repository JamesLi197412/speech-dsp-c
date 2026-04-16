//
// Created by James Li on 10.04.26.
//

#ifndef SPECTRAL_H
#define SPECTRAL_H

#include <stddef.h>
#include "fft.h"

typedef struct {
    Complex32 *data;      /* row-major: num_frames x fft_size */
    size_t num_frames;
    size_t fft_size;
    size_t num_bins;      /* fft_size / 2 + 1 */
} ComplexSpectrogram;

typedef struct {
    float *data;
    size_t num_bins;
} PowerSpectrum;

/* Lifecycle */
void complex_spectrogram_free(ComplexSpectrogram *spec);
void power_spectrum_free(PowerSpectrum *psd);

/* STFT analysis */
ComplexSpectrogram stft_complex_from_frames(
    const Frames *frames,
    const FftPlan *plan,
    const float *analysis_window,
    size_t window_length
);

Spectrogram power_spectrogram_from_complex(const ComplexSpectrogram *spec);

/* Welch-style PSD estimate from a power spectrogram.
 * Assumes the spectrogram was built from windowed frames.
 * This version corrects for window power but does not convert to power/Hz units.
 */
PowerSpectrum welch_psd_from_power_spectrogram(
    const Spectrogram *spec,
    const float *analysis_window,
    size_t window_length
);

/* Log-domain conversions */
void spectrogram_log_power_inplace(Spectrogram *spec, float floor_value);
void spectrogram_to_db_inplace(Spectrogram *spec, float floor_value);

/* Gain functions */
void spectral_subtraction_gain_from_noisy_and_noise_psd(
    const PowerSpectrum *noisy_psd,
    const PowerSpectrum *noise_psd,
    float *gain_out,
    size_t gain_length
);

void wiener_gain_from_noisy_and_noise_psd(
    const PowerSpectrum *noisy_psd,
    const PowerSpectrum *noise_psd,
    float *gain_out,
    size_t gain_length
);

/* Apply a real-valued frequency gain to the full complex STFT.
 * The one-sided gain is mirrored onto the conjugate bins.
 */
void apply_gain_to_complex_spectrogram_inplace(
    ComplexSpectrogram *spec,
    const float *gain,
    size_t gain_length
);

/* ISTFT reconstruction with overlap-add.
 * Returns 1 on success, 0 on failure.
 * The output buffer is heap-allocated and must be freed by the caller.
 */
int istft_overlap_add(
    const ComplexSpectrogram *spec,
    const FftPlan *plan,
    size_t frame_length,
    size_t hop_length,
    const float *synthesis_window,
    size_t window_length,
    float **output,
    size_t *output_length
);


#endif

