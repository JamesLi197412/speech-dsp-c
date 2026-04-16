//
// Created by James Li on 10.04.26.
//

#ifndef FFT_H
#define FFT_H

#include <stddef.h>
#include "framing.h"

typedef struct {
    float re;
    float im;
} Complex32;

typedef struct {
    float *data;          /* row-major: num_frames x num_bins */
    size_t num_frames;
    size_t num_bins;      /* fft_size / 2 + 1 */
    size_t fft_size;
} Spectrogram;

typedef struct {
    size_t fft_size;
    size_t num_stages;
    Complex32 *twiddles;  /* length = fft_size / 2 */
    size_t *bit_reverse;  /* length = fft_size */
} FftPlan;

/* Plan lifecycle */
int fft_plan_init(FftPlan *plan, size_t fft_size);
void fft_plan_free(FftPlan *plan);

/* Spectrogram lifecycle */
void spectrogram_free(Spectrogram *spec);

/* In-place radix-2 FFT on complex data.
 * inverse = 0 -> forward FFT
 * inverse != 0 -> inverse FFT
 */
int fft_complex_inplace(Complex32 *buffer, const FftPlan *plan, int inverse);

/* Real-input forward FFT with optional window.
 * If window is NULL, no window is applied.
 * If window is non-NULL, window_length must be >= input_length.
 * input_length may be <= fft_size; remaining samples are zero-padded.
 */
int fft_real_forward(
    const float *input,
    size_t input_length,
    const float *window,
    size_t window_length,
    Complex32 *spectrum,
    const FftPlan *plan
);

/* One-sided power spectrum from a full complex FFT result. */
void fft_power_spectrum_half(
    const Complex32 *spectrum,
    size_t fft_size,
    float *power_out
);

/* STFT power spectrogram from framed audio.
 * If window is NULL, frames are assumed already windowed.
 * If window is non-NULL, it is applied here.
 */
Spectrogram stft_power_from_frames(
    const Frames *frames,
    const FftPlan *plan,
    const float *window,
    size_t window_length
);

#endif


