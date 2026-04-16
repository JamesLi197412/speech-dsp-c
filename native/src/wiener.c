//
// Created by James Li on 10.04.26.
//

#include "../include/wiener.h"

#include <stdlib.h>
#include <string.h>

static GainMatrix gain_matrix_make(size_t num_frames, size_t num_bins) {
    GainMatrix matrix = {0};
    size_t total;

    if (num_frames == 0 || num_bins == 0) {
        return matrix;
    }

    if (num_frames > SIZE_MAX / num_bins) {
        return matrix;
    }
    total = num_frames * num_bins;

    if (total > SIZE_MAX / sizeof(float)) {
        return matrix;
    }

    matrix.data = (float *)calloc(total, sizeof(float));
    if (!matrix.data) {
        return matrix;
    }

    matrix.num_frames = num_frames;
    matrix.num_bins = num_bins;
    return matrix;
}

static float wiener_clampf(float x, float lo, float hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

static size_t mirrored_gain_bin(size_t fft_bin, size_t fft_size) {
    size_t nyquist = fft_size / 2u;

    if (fft_bin <= nyquist) {
        return fft_bin;
    }

    return fft_size - fft_bin;
}

static WienerConfig wiener_sanitize_config(const WienerConfig *config) {
    WienerConfig cfg = config ? *config : wiener_default_config();

    if (cfg.decision_directed_alpha < 0.0f) {
        cfg.decision_directed_alpha = 0.0f;
    }
    if (cfg.decision_directed_alpha > 1.0f) {
        cfg.decision_directed_alpha = 1.0f;
    }

    if (cfg.gain_floor < 0.0f) {
        cfg.gain_floor = 0.0f;
    }
    if (cfg.gain_floor > 1.0f) {
        cfg.gain_floor = 1.0f;
    }

    if (cfg.noise_overestimation < 1.0f) {
        cfg.noise_overestimation = 1.0f;
    }

    return cfg;
}

static int wiener_state_is_usable(const WienerState *state, size_t num_bins) {
    if (!state) {
        return 0;
    }

    if (!state->prev_gain || !state->prev_posterior_snr) {
        return 0;
    }

    if (state->num_bins != num_bins) {
        return 0;
    }

    return 1;
}

WienerConfig wiener_default_config(void) {
    WienerConfig cfg;

    cfg.decision_directed_alpha = 0.96f;
    cfg.gain_floor = 0.05f;
    cfg.noise_overestimation = 1.0f;
    cfg.use_decision_directed = 1;

    return cfg;
}

int wiener_state_init(WienerState *state, size_t num_bins) {
    if (!state || num_bins == 0) {
        return 0;
    }

    state->prev_gain = NULL;
    state->prev_posterior_snr = NULL;
    state->num_bins = 0;
    state->initialized = 0;

    state->prev_gain = (float *)calloc(num_bins, sizeof(float));
    state->prev_posterior_snr = (float *)calloc(num_bins, sizeof(float));

    if (!state->prev_gain || !state->prev_posterior_snr) {
        free(state->prev_gain);
        free(state->prev_posterior_snr);
        state->prev_gain = NULL;
        state->prev_posterior_snr = NULL;
        return 0;
    }

    state->num_bins = num_bins;
    state->initialized = 0;
    return 1;
}

void wiener_state_reset(WienerState *state) {
    if (!state) {
        return;
    }

    if (state->prev_gain) {
        memset(state->prev_gain, 0, state->num_bins * sizeof(float));
    }

    if (state->prev_posterior_snr) {
        memset(state->prev_posterior_snr, 0, state->num_bins * sizeof(float));
    }

    state->initialized = 0;
}

void wiener_state_free(WienerState *state) {
    if (!state) {
        return;
    }

    free(state->prev_gain);
    free(state->prev_posterior_snr);

    state->prev_gain = NULL;
    state->prev_posterior_snr = NULL;
    state->num_bins = 0;
    state->initialized = 0;
}

void gain_matrix_free(GainMatrix *matrix) {
    if (!matrix) {
        return;
    }

    free(matrix->data);
    matrix->data = NULL;
    matrix->num_frames = 0;
    matrix->num_bins = 0;
}

void wiener_gain_frame_decision_directed(
    const float *noisy_power_row,
    const float *noise_power_row,
    float *gain_out,
    size_t num_bins,
    const WienerConfig *config,
    WienerState *state
) {
    WienerConfig cfg;
    int use_state;
    size_t k;

    if (!noisy_power_row || !noise_power_row || !gain_out || num_bins == 0) {
        return;
    }

    cfg = wiener_sanitize_config(config);
    use_state = cfg.use_decision_directed && wiener_state_is_usable(state, num_bins);

    for (k = 0; k < num_bins; ++k) {
        float noisy = noisy_power_row[k];
        float noise = noise_power_row[k] * cfg.noise_overestimation;
        float gamma;
        float xi_inst;
        float xi;
        float gain;

        if (noise < 1e-8f) {
            noise = 1e-8f;
        }

        /* Prevent posterior SNR from collapsing below 1. */
        if (noisy < noise) {
            noisy = noise;
        }

        gamma = noisy / noise;
        xi_inst = gamma - 1.0f;
        if (xi_inst < 0.0f) {
            xi_inst = 0.0f;
        }

        if (use_state && state->initialized) {
            float prev_term =
                state->prev_gain[k] *
                state->prev_gain[k] *
                state->prev_posterior_snr[k];

            if (prev_term < 0.0f) {
                prev_term = 0.0f;
            }

            xi =
                cfg.decision_directed_alpha * prev_term +
                (1.0f - cfg.decision_directed_alpha) * xi_inst;
        } else {
            /* First frame fallback: no previous state available yet. */
            xi = xi_inst;
        }

        if (xi < 0.0f) {
            xi = 0.0f;
        }

        gain = xi / (1.0f + xi);
        gain = wiener_clampf(gain, cfg.gain_floor, 1.0f);

        gain_out[k] = gain;

        if (use_state) {
            state->prev_gain[k] = gain;
            state->prev_posterior_snr[k] = gamma;
        }
    }

    if (use_state) {
        state->initialized = 1;
    }
}

GainMatrix wiener_gain_matrix_from_noise_estimate_with_state(
    const Spectrogram *noisy_power,
    const NoisePsdEstimate *noise_estimate,
    const WienerConfig *config,
    WienerState *state
) {
    GainMatrix gain = {0};
    size_t t;

    if (!noisy_power || !noisy_power->data || !noise_estimate || !noise_estimate->track) {
        return gain;
    }

    if (noisy_power->num_frames == 0 || noisy_power->num_bins == 0) {
        return gain;
    }

    if (noise_estimate->num_frames != noisy_power->num_frames ||
        noise_estimate->num_bins != noisy_power->num_bins) {
        return gain;
    }

    if (!wiener_state_is_usable(state, noisy_power->num_bins)) {
        return gain;
    }

    gain = gain_matrix_make(noisy_power->num_frames, noisy_power->num_bins);
    if (!gain.data) {
        return gain;
    }

    for (t = 0; t < noisy_power->num_frames; ++t) {
        const float *noisy_row = noisy_power->data + t * noisy_power->num_bins;
        const float *noise_row = noise_estimate->track + t * noise_estimate->num_bins;
        float *gain_row = gain.data + t * gain.num_bins;

        wiener_gain_frame_decision_directed(
            noisy_row,
            noise_row,
            gain_row,
            gain.num_bins,
            config,
            state
        );
    }

    return gain;
}

GainMatrix wiener_gain_matrix_from_noise_estimate(
    const Spectrogram *noisy_power,
    const NoisePsdEstimate *noise_estimate,
    const WienerConfig *config
) {
    GainMatrix gain = {0};
    WienerState state = {0};

    if (!noisy_power) {
        return gain;
    }

    if (!wiener_state_init(&state, noisy_power->num_bins)) {
        return gain;
    }

    gain = wiener_gain_matrix_from_noise_estimate_with_state(
        noisy_power,
        noise_estimate,
        config,
        &state
    );

    wiener_state_free(&state);
    return gain;
}

void apply_gain_matrix_to_complex_spectrogram_inplace(
    ComplexSpectrogram *spec,
    const GainMatrix *gain
) {
    size_t t;
    size_t k;

    if (!spec || !spec->data || !gain || !gain->data) {
        return;
    }

    if (spec->num_frames != gain->num_frames) {
        return;
    }

    for (t = 0; t < spec->num_frames; ++t) {
        Complex32 *frame = spec->data + t * spec->fft_size;
        const float *gain_row = gain->data + t * gain->num_bins;

        for (k = 0; k < spec->fft_size; ++k) {
            size_t gain_bin = mirrored_gain_bin(k, spec->fft_size);

            if (gain_bin < gain->num_bins) {
                frame[k].re *= gain_row[gain_bin];
                frame[k].im *= gain_row[gain_bin];
            }
        }
    }
}
