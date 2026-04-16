//
// Created by James Li on 10.04.26.
//

#ifndef VAD_H
#define VAD_H

#include <stddef.h>
#include <stdint.h>

#include "framing.h"

/*
 * Suggested starting values for 16 kHz speech, 25 ms frames, 10 ms hop:
 *
 *   snr_threshold_db   = 6.0f
 *   zcr_threshold      = 0.18f
 *   unvoiced_rms_ratio = 1.8f
 *   noise_init_frames  = 10
 *   hangover_frames    = 8
 *   noise_update_alpha = 0.95f
 *   use_zcr_support    = 1
 *
 * Notes:
 * - The primary decision is based on RMS relative to an adaptive noise floor.
 * - ZCR is used only as a support cue for unvoiced speech, not as a hard gate.
 */

typedef struct {
    float snr_threshold_db;     /* primary threshold above adaptive noise floor */
    float zcr_threshold;        /* supports unvoiced speech detection */
    float unvoiced_rms_ratio;   /* RMS must exceed noise_floor * this ratio */
    size_t noise_init_frames;   /* frames used to initialize noise floor */
    size_t hangover_frames;     /* keep speech active for N frames after detection */
    float noise_update_alpha;   /* EMA factor for noise floor updates, typically 0.90-0.99 */
    uint8_t use_zcr_support;    /* 1 = allow ZCR-based support path, 0 = RMS/SNR only */
} VadConfig;

typedef struct {
    float *rms;
    float *zcr;
    float *snr_db;
    float *noise_floor_rms;
    uint8_t *speech;
    size_t num_frames;
} VadResult;

typedef struct {
    float start_sec;
    float end_sec;
} VadReferenceSegment;

typedef struct {
    size_t true_positive;
    size_t false_positive;
    size_t false_negative;
    size_t true_negative;
    float precision;
    float recall;
    float f1;
    float accuracy;
} VadMetrics;

/* Convenience constructor for a practical starting config. */
VadConfig vad_default_config_16k(void);

/* Main adaptive RMS + ZCR VAD. */
VadResult vad_run_adaptive_energy_zcr(const Frames *frames, const VadConfig *config);

/* Free heap-owned arrays in a VadResult. */
void vad_result_free(VadResult *result);

/* Build a frame-level reference speech mask from manual time segments. */
void vad_reference_mask_from_segments(
    uint8_t *mask_out,
    size_t num_frames,
    float hop_sec,
    float frame_length_sec,
    const VadReferenceSegment *segments,
    size_t num_segments
);

/* Compare predicted and reference masks. */
VadMetrics vad_compare_masks(
    const uint8_t *reference_mask,
    const uint8_t *predicted_mask,
    size_t num_frames
);

#endif

