/* native/include/wiener.h */

#ifndef WIENER_H
#define WIENER_H

#include <stddef.h>
#include <stdint.h>

#include "noise_psd.h"
#include "spectral.h"

typedef struct {
    float *data;          /* row-major: num_frames x num_bins */
    size_t num_frames;
    size_t num_bins;
} GainMatrix;

typedef struct {
    float decision_directed_alpha; /* typical: 0.90f to 0.98f */
    float gain_floor;              /* e.g. 0.05f */
    float noise_overestimation;    /* >= 1.0f, e.g. 1.0f to 1.5f */
    uint8_t use_decision_directed; /* 1 = DD Wiener, 0 = instant Wiener */
} WienerConfig;

/*
 * Explicit decision-directed state.
 *
 * For frame t, the classic Ephraim-Malah prior estimate uses:
 *
 *   xi(t) = alpha * G(t-1)^2 * gamma(t-1)
 *         + (1 - alpha) * max(gamma(t) - 1, 0)
 *
 * So we keep:
 * - prev_gain[k]          = G(k, t-1)
 * - prev_posterior_snr[k] = gamma(k, t-1)
 */
typedef struct {
    float *prev_gain;            /* length = num_bins */
    float *prev_posterior_snr;   /* length = num_bins */
    size_t num_bins;
    uint8_t initialized;        /* 0 until first frame is processed */
} WienerState;

/* Practical defaults for offline speech enhancement. */
WienerConfig wiener_default_config(void);

/* State lifecycle. */
int wiener_state_init(WienerState *state, size_t num_bins);
void wiener_state_reset(WienerState *state);
void wiener_state_free(WienerState *state);

/* Gain matrix lifecycle. */
void gain_matrix_free(GainMatrix *matrix);

/*
 * Compute one frame of Wiener gain from one frame of noisy power and
 * one frame of noise PSD.
 *
 * If config->use_decision_directed == 1 and state is valid, the function
 * uses the classic decision-directed prior SNR update.
 *
 * If state is NULL or not initialized yet, it falls back to the
 * instantaneous prior estimate for the first frame.
 */
void wiener_gain_frame_decision_directed(
    const float *noisy_power_row,
    const float *noise_power_row,
    float *gain_out,
    size_t num_bins,
    const WienerConfig *config,
    WienerState *state
);

/*
 * Offline convenience API:
 * builds a gain matrix over all frames using an internally managed state.
 */
GainMatrix wiener_gain_matrix_from_noise_estimate(
    const Spectrogram *noisy_power,
    const NoisePsdEstimate *noise_estimate,
    const WienerConfig *config
);

/*
 * Advanced / streaming API:
 * same as above, but reuses caller-owned WienerState so the recursive
 * DD memory can continue across chunks.
 */
GainMatrix wiener_gain_matrix_from_noise_estimate_with_state(
    const Spectrogram *noisy_power,
    const NoisePsdEstimate *noise_estimate,
    const WienerConfig *config,
    WienerState *state
);

/* Apply a one-sided gain matrix to the full complex STFT in place. */
void apply_gain_matrix_to_complex_spectrogram_inplace(
    ComplexSpectrogram *spec,
    const GainMatrix *gain
);

#endif
