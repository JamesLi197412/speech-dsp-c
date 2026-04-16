//
// Created by James Li on 12.04.26.
//

#include "../include/noise_psd.h"

#include <stdlib.h>
#include <string.h>

static float noise_psd_clamp_power(float x, float min_noise_power) {
    if (x < min_noise_power) {
        return min_noise_power;
    }
    return x;
}

static NoisePsdEstimate noise_psd_estimate_make(size_t num_frames, size_t num_bins) {
    NoisePsdEstimate estimate;
    estimate.track = NULL;
    estimate.final_psd = NULL;
    estimate.num_frames = 0;
    estimate.num_bins = 0;

    if (num_frames == 0 || num_bins == 0) {
        return estimate;
    }

    estimate.track = (float *)calloc(num_frames * num_bins, sizeof(float));
    estimate.final_psd = (float *)calloc(num_bins, sizeof(float));

    if (!estimate.track || !estimate.final_psd) {
        free(estimate.track);
        free(estimate.final_psd);
        estimate.track = NULL;
        estimate.final_psd = NULL;
        return estimate;
    }

    estimate.num_frames = num_frames;
    estimate.num_bins = num_bins;
    return estimate;
}

static float noise_psd_frame_mean_power(const float *frame, size_t num_bins) {
    float sum = 0.0f;
    size_t k;

    if (!frame || num_bins == 0) {
        return 0.0f;
    }

    for (k = 0; k < num_bins; ++k) {
        sum += frame[k];
    }

    return sum / (float)num_bins;
}

/*
 * Bootstrap the initial PSD from:
 * 1. non-speech frames inside the first init_frames, if available
 * 2. otherwise low-energy frames inside the first init_frames
 * 3. otherwise all frames inside the bootstrap region
 */
static int noise_psd_bootstrap_initial(
    float *state,
    size_t num_bins,
    const Spectrogram *power_spec,
    const VadResult *vad,
    const NoisePsdConfig *config
) {
    size_t limit;
    size_t t;
    size_t k;
    size_t selected_count = 0;
    float bootstrap_mean_energy = 0.0f;

    if (!state || !power_spec || !power_spec->data || !vad || !vad->speech || !config) {
        return 0;
    }

    if (num_bins != power_spec->num_bins || vad->num_frames != power_spec->num_frames) {
        return 0;
    }

    limit = config->init_frames;
    if (limit == 0 || limit > power_spec->num_frames) {
        limit = power_spec->num_frames;
    }

    if (limit == 0) {
        return 0;
    }

    /* First try: use explicit non-speech frames from VAD. */
    for (t = 0; t < limit; ++t) {
        if (vad->speech[t] == 0) {
            const float *frame = power_spec->data + t * num_bins;
            for (k = 0; k < num_bins; ++k) {
                state[k] += noise_psd_clamp_power(frame[k], config->min_noise_power);
            }
            ++selected_count;
        }
    }

    if (selected_count > 0) {
        for (k = 0; k < num_bins; ++k) {
            state[k] /= (float)selected_count;
        }
        return 1;
    }

    /* Second try: low-energy fallback inside the bootstrap region. */
    if (config->use_low_energy_fallback) {
        for (t = 0; t < limit; ++t) {
            const float *frame = power_spec->data + t * num_bins;
            bootstrap_mean_energy += noise_psd_frame_mean_power(frame, num_bins);
        }
        bootstrap_mean_energy /= (float)limit;

        for (t = 0; t < limit; ++t) {
            const float *frame = power_spec->data + t * num_bins;
            float mean_energy = noise_psd_frame_mean_power(frame, num_bins);

            if (mean_energy <= bootstrap_mean_energy) {
                for (k = 0; k < num_bins; ++k) {
                    state[k] += noise_psd_clamp_power(frame[k], config->min_noise_power);
                }
                ++selected_count;
            }
        }
    }

    if (selected_count > 0) {
        for (k = 0; k < num_bins; ++k) {
            state[k] /= (float)selected_count;
        }
        return 1;
    }

    /* Last fallback: average the whole bootstrap region. */
    for (t = 0; t < limit; ++t) {
        const float *frame = power_spec->data + t * num_bins;
        for (k = 0; k < num_bins; ++k) {
            state[k] += noise_psd_clamp_power(frame[k], config->min_noise_power);
        }
    }

    for (k = 0; k < num_bins; ++k) {
        state[k] /= (float)limit;
    }

    return 1;
}

static void noise_psd_update_non_speech_frame(
    float *state,
    const float *frame,
    size_t num_bins,
    float alpha,
    float min_noise_power
) {
    size_t k;

    for (k = 0; k < num_bins; ++k) {
        float observed = noise_psd_clamp_power(frame[k], min_noise_power);
        state[k] = alpha * state[k] + (1.0f - alpha) * observed;
    }
}

static void noise_psd_update_speech_frame(
    float *state,
    const float *frame,
    size_t num_bins,
    float alpha,
    float min_noise_power
) {
    size_t k;

    for (k = 0; k < num_bins; ++k) {
        float observed = noise_psd_clamp_power(frame[k], min_noise_power);

        /* During speech, do not let the noise estimate jump upward.
         * Only allow slow downward relaxation if the observed power is lower.
         */
        if (observed < state[k]) {
            state[k] = alpha * state[k] + (1.0f - alpha) * observed;
        }

        if (state[k] < min_noise_power) {
            state[k] = min_noise_power;
        }
    }
}

NoisePsdConfig noise_psd_default_config(void) {
    NoisePsdConfig cfg;
    cfg.non_speech_alpha = 0.90f;
    cfg.speech_alpha = 0.995f;
    cfg.init_frames = 10;
    cfg.min_noise_power = 1e-8f;
    cfg.use_low_energy_fallback = 1;
    return cfg;
}

NoisePsdEstimate noise_psd_estimate_from_vad(
    const Spectrogram *power_spec,
    const VadResult *vad,
    const NoisePsdConfig *config
) {
    NoisePsdEstimate estimate = {0};
    NoisePsdConfig local_cfg;
    float *state = NULL;
    size_t t;

    if (!power_spec || !power_spec->data || !vad || !vad->speech) {
        return estimate;
    }

    if (power_spec->num_frames == 0 || power_spec->num_bins == 0) {
        return estimate;
    }

    if (vad->num_frames != power_spec->num_frames) {
        return estimate;
    }

    local_cfg = config ? *config : noise_psd_default_config();

    if (local_cfg.non_speech_alpha < 0.0f) {
        local_cfg.non_speech_alpha = 0.0f;
    }
    if (local_cfg.non_speech_alpha > 1.0f) {
        local_cfg.non_speech_alpha = 1.0f;
    }
    if (local_cfg.speech_alpha < 0.0f) {
        local_cfg.speech_alpha = 0.0f;
    }
    if (local_cfg.speech_alpha > 1.0f) {
        local_cfg.speech_alpha = 1.0f;
    }
    if (local_cfg.min_noise_power <= 0.0f) {
        local_cfg.min_noise_power = 1e-8f;
    }

    estimate = noise_psd_estimate_make(power_spec->num_frames, power_spec->num_bins);
    if (!estimate.track) {
        return estimate;
    }

    state = (float *)calloc(power_spec->num_bins, sizeof(float));
    if (!state) {
        noise_psd_estimate_free(&estimate);
        return estimate;
    }

    if (!noise_psd_bootstrap_initial(
            state,
            power_spec->num_bins,
            power_spec,
            vad,
            &local_cfg)) {
        free(state);
        noise_psd_estimate_free(&estimate);
        return estimate;
    }

    /* For each frame:
     * 1. store the current noise estimate as the estimate used for this frame
     * 2. update the state using the frame and VAD decision
     */
    for (t = 0; t < power_spec->num_frames; ++t) {
        const float *frame = power_spec->data + t * power_spec->num_bins;
        float *track_row = estimate.track + t * estimate.num_bins;

        memcpy(track_row, state, estimate.num_bins * sizeof(float));

        if (vad->speech[t] == 0) {
            noise_psd_update_non_speech_frame(
                state,
                frame,
                estimate.num_bins,
                local_cfg.non_speech_alpha,
                local_cfg.min_noise_power
            );
        } else {
            noise_psd_update_speech_frame(
                state,
                frame,
                estimate.num_bins,
                local_cfg.speech_alpha,
                local_cfg.min_noise_power
            );
        }
    }

    memcpy(estimate.final_psd, state, estimate.num_bins * sizeof(float));
    free(state);
    return estimate;
}

void noise_psd_estimate_free(NoisePsdEstimate *estimate) {
    if (!estimate) {
        return;
    }

    free(estimate->track);
    free(estimate->final_psd);

    estimate->track = NULL;
    estimate->final_psd = NULL;
    estimate->num_frames = 0;
    estimate->num_bins = 0;
}

