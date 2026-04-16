//
// Created by James Li on 10.04.26.
//
#include "../include/vad.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static VadResult vad_make(size_t num_frames) {
    VadResult result;
    result.rms = NULL;
    result.zcr = NULL;
    result.snr_db = NULL;
    result.noise_floor_rms = NULL;
    result.speech = NULL;
    result.num_frames = 0;

    if (num_frames == 0) {
        return result;
    }

    result.rms = (float *)calloc(num_frames, sizeof(float));
    result.zcr = (float *)calloc(num_frames, sizeof(float));
    result.snr_db = (float *)calloc(num_frames, sizeof(float));
    result.noise_floor_rms = (float *)calloc(num_frames, sizeof(float));
    result.speech = (uint8_t *)calloc(num_frames, sizeof(uint8_t));

    if (!result.rms || !result.zcr || !result.snr_db || !result.noise_floor_rms || !result.speech) {
        free(result.rms);
        free(result.zcr);
        free(result.snr_db);
        free(result.noise_floor_rms);
        free(result.speech);

        result.rms = NULL;
        result.zcr = NULL;
        result.snr_db = NULL;
        result.noise_floor_rms = NULL;
        result.speech = NULL;
        result.num_frames = 0;
        return result;
    }

    result.num_frames = num_frames;
    return result;
}

static float vad_frame_rms(const float *frame, size_t frame_length) {
    float sum_sq = 0.0f;
    size_t i;

    if (!frame || frame_length == 0) {
        return 0.0f;
    }

    for (i = 0; i < frame_length; ++i) {
        sum_sq += frame[i] * frame[i];
    }

    return sqrtf(sum_sq / (float)frame_length);
}

static int vad_sample_sign(float x) {
    if (x > 0.0f) {
        return 1;
    }
    if (x < 0.0f) {
        return -1;
    }
    return 0;
}

/*
 * ZCR with explicit zero handling:
 * - exact zeros are skipped
 * - crossings are counted only between consecutive non-zero signs
 */
static float vad_frame_zcr(const float *frame, size_t frame_length) {
    size_t crossings = 0;
    size_t valid_pairs = 0;
    size_t i;
    int prev_sign = 0;

    if (!frame || frame_length < 2) {
        return 0.0f;
    }

    for (i = 0; i < frame_length; ++i) {
        int sign = vad_sample_sign(frame[i]);

        if (sign == 0) {
            continue;
        }

        if (prev_sign != 0) {
            ++valid_pairs;
            if (sign != prev_sign) {
                ++crossings;
            }
        }

        prev_sign = sign;
    }

    if (valid_pairs == 0) {
        return 0.0f;
    }

    return (float)crossings / (float)valid_pairs;
}

static void vad_apply_hangover_inplace(uint8_t *speech, size_t num_frames, size_t hangover_frames) {
    size_t i;
    size_t remaining = 0;

    if (!speech || num_frames == 0 || hangover_frames == 0) {
        return;
    }

    for (i = 0; i < num_frames; ++i) {
        if (speech[i]) {
            remaining = hangover_frames;
        } else if (remaining > 0) {
            speech[i] = 1;
            --remaining;
        }
    }
}

/*
 * Estimate the initial noise floor from the first K frames.
 * Instead of a raw mean, use the mean of the lower-energy half
 * (approximated as values below the first-pass mean). This is
 * simple and more robust if speech starts early.
 */
static float vad_estimate_initial_noise_floor(
    const float *rms,
    size_t num_frames,
    size_t noise_init_frames
) {
    size_t limit;
    size_t i;
    float mean = 0.0f;
    float quiet_sum = 0.0f;
    size_t quiet_count = 0;

    if (!rms || num_frames == 0) {
        return 1e-6f;
    }

    limit = noise_init_frames;
    if (limit == 0 || limit > num_frames) {
        limit = num_frames;
    }

    for (i = 0; i < limit; ++i) {
        mean += rms[i];
    }
    mean /= (float)limit;

    for (i = 0; i < limit; ++i) {
        if (rms[i] <= mean) {
            quiet_sum += rms[i];
            ++quiet_count;
        }
    }

    if (quiet_count == 0) {
        quiet_sum = mean;
        quiet_count = 1;
    }

    quiet_sum /= (float)quiet_count;

    if (quiet_sum < 1e-6f) {
        quiet_sum = 1e-6f;
    }

    return quiet_sum;
}

VadConfig vad_default_config_16k(void) {
    VadConfig cfg;
    cfg.snr_threshold_db = 6.0f;
    cfg.zcr_threshold = 0.18f;
    cfg.unvoiced_rms_ratio = 1.8f;
    cfg.noise_init_frames = 10;
    cfg.hangover_frames = 8;
    cfg.noise_update_alpha = 0.95f;
    cfg.use_zcr_support = 1;
    return cfg;
}

VadResult vad_run_adaptive_energy_zcr(const Frames *frames, const VadConfig *config) {
    VadResult result = {0};
    VadConfig local_cfg;
    float noise_floor;
    float alpha;
    size_t frame_index;

    if (!frames || !frames->data || frames->num_frames == 0 || frames->frame_length == 0) {
        return result;
    }

    local_cfg = config ? *config : vad_default_config_16k();

    if (local_cfg.noise_update_alpha < 0.0f) {
        local_cfg.noise_update_alpha = 0.0f;
    }
    if (local_cfg.noise_update_alpha > 1.0f) {
        local_cfg.noise_update_alpha = 1.0f;
    }
    alpha = local_cfg.noise_update_alpha;

    result = vad_make(frames->num_frames);
    if (!result.rms) {
        return result;
    }

    /* Pass 1: measure per-frame RMS and ZCR. */
    for (frame_index = 0; frame_index < frames->num_frames; ++frame_index) {
        const float *frame = frames->data + frame_index * frames->frame_length;
        result.rms[frame_index] = vad_frame_rms(frame, frames->frame_length);
        result.zcr[frame_index] = vad_frame_zcr(frame, frames->frame_length);
    }

    /* Pass 2: initialize adaptive noise floor from early low-energy frames. */
    noise_floor = vad_estimate_initial_noise_floor(
        result.rms,
        result.num_frames,
        local_cfg.noise_init_frames
    );

    /* Pass 3: classify frames using adaptive SNR + optional ZCR support. */
    for (frame_index = 0; frame_index < result.num_frames; ++frame_index) {
        float rms = result.rms[frame_index];
        float zcr = result.zcr[frame_index];
        float snr_db;
        uint8_t is_speech = 0;

        snr_db = 20.0f * log10f((rms + 1e-8f) / (noise_floor + 1e-8f));

        result.snr_db[frame_index] = snr_db;
        result.noise_floor_rms[frame_index] = noise_floor;

        /* Primary voiced / strong-speech decision. */
        if (snr_db >= local_cfg.snr_threshold_db) {
            is_speech = 1;
        }

        /* Secondary unvoiced-speech support path:
         * allow high-ZCR fricatives if they still sit above the noise floor.
         */
        if (!is_speech &&
            local_cfg.use_zcr_support &&
            zcr >= local_cfg.zcr_threshold &&
            rms >= local_cfg.unvoiced_rms_ratio * noise_floor) {
            is_speech = 1;
        }

        result.speech[frame_index] = is_speech;

        /* Update noise floor mostly on non-speech frames.
         * This makes the threshold adaptive across clips and speakers.
         */
        if (!is_speech) {
            noise_floor = alpha * noise_floor + (1.0f - alpha) * rms;
        } else if (rms < noise_floor) {
            /* Small downward relaxation if a speech frame is unexpectedly quiet. */
            noise_floor = 0.98f * noise_floor + 0.02f * rms;
        }

        if (noise_floor < 1e-6f) {
            noise_floor = 1e-6f;
        }
    }

    vad_apply_hangover_inplace(result.speech, result.num_frames, local_cfg.hangover_frames);
    return result;
}

void vad_result_free(VadResult *result) {
    if (!result) {
        return;
    }

    free(result->rms);
    free(result->zcr);
    free(result->snr_db);
    free(result->noise_floor_rms);
    free(result->speech);

    result->rms = NULL;
    result->zcr = NULL;
    result->snr_db = NULL;
    result->noise_floor_rms = NULL;
    result->speech = NULL;
    result->num_frames = 0;
}

void vad_reference_mask_from_segments(
    uint8_t *mask_out,
    size_t num_frames,
    float hop_sec,
    float frame_length_sec,
    const VadReferenceSegment *segments,
    size_t num_segments
) {
    size_t frame_index;
    size_t seg_index;

    if (!mask_out || !segments || num_frames == 0) {
        return;
    }

    memset(mask_out, 0, num_frames * sizeof(uint8_t));

    for (frame_index = 0; frame_index < num_frames; ++frame_index) {
        float frame_center_sec = (float)frame_index * hop_sec + 0.5f * frame_length_sec;

        for (seg_index = 0; seg_index < num_segments; ++seg_index) {
            if (frame_center_sec >= segments[seg_index].start_sec &&
                frame_center_sec < segments[seg_index].end_sec) {
                mask_out[frame_index] = 1;
                break;
            }
        }
    }
}

VadMetrics vad_compare_masks(
    const uint8_t *reference_mask,
    const uint8_t *predicted_mask,
    size_t num_frames
) {
    VadMetrics metrics;
    size_t i;

    metrics.true_positive = 0;
    metrics.false_positive = 0;
    metrics.false_negative = 0;
    metrics.true_negative = 0;
    metrics.precision = 0.0f;
    metrics.recall = 0.0f;
    metrics.f1 = 0.0f;
    metrics.accuracy = 0.0f;

    if (!reference_mask || !predicted_mask || num_frames == 0) {
        return metrics;
    }

    for (i = 0; i < num_frames; ++i) {
        if (reference_mask[i] && predicted_mask[i]) {
            ++metrics.true_positive;
        } else if (!reference_mask[i] && predicted_mask[i]) {
            ++metrics.false_positive;
        } else if (reference_mask[i] && !predicted_mask[i]) {
            ++metrics.false_negative;
        } else {
            ++metrics.true_negative;
        }
    }

    {
        float tp = (float)metrics.true_positive;
        float fp = (float)metrics.false_positive;
        float fn = (float)metrics.false_negative;
        float tn = (float)metrics.true_negative;
        float total = tp + fp + fn + tn;

        metrics.precision = (tp + fp > 0.0f) ? tp / (tp + fp) : 0.0f;
        metrics.recall = (tp + fn > 0.0f) ? tp / (tp + fn) : 0.0f;
        metrics.f1 = (metrics.true_positive > 0)
            ? (2.0f * tp) / (2.0f * tp + fp + fn)
            : 0.0f;
        metrics.accuracy = (total > 0.0f)
            ? (tp + tn) / total
            : 0.0f;
    }

    return metrics;
}
