//
// Created by James Li on 12.04.26.
//
#ifndef NOISE_PSD_H
#define NOISE_PSD_H

#include <stddef.h>
#include <stdint.h>

#include "spectral.h"
#include "vad.h"

/*
 * Practical starting values for offline speech enhancement:
 *
 *   non_speech_alpha      = 0.90f
 *   speech_alpha          = 0.995f
 *   init_frames           = 10
 *   min_noise_power       = 1e-8f
 *   use_low_energy_fallback = 1
 *
 * Interpretation:
 * - non_speech_alpha controls how quickly the estimate follows frames marked
 *   as noise / silence.
 * - speech_alpha controls a very slow downward relaxation during speech.
 * - init_frames uses the first K frames for bootstrap, with a low-energy
 *   fallback if VAD finds no non-speech there.
 */

typedef struct {
    float non_speech_alpha;       /* faster adaptation on non-speech frames */
    float speech_alpha;           /* very slow adaptation during speech */
    size_t init_frames;           /* bootstrap region at start of clip */
    float min_noise_power;        /* lower clamp to avoid zeros */
    uint8_t use_low_energy_fallback;
} NoisePsdConfig;

typedef struct {
    float *track;                 /* row-major: num_frames x num_bins */
    float *final_psd;             /* length = num_bins */
    size_t num_frames;
    size_t num_bins;
} NoisePsdEstimate;

/* Returns a practical default config for speech enhancement experiments. */
NoisePsdConfig noise_psd_default_config(void);

/*
 * Estimate a tracked noise PSD from a power spectrogram and a frame-level VAD.
 *
 * Assumptions:
 * - power_spec is a one-sided power spectrogram (nonnegative)
 * - vad->speech[t] == 0 means frame t is treated as non-speech
 */
NoisePsdEstimate noise_psd_estimate_from_vad(
    const Spectrogram *power_spec,
    const VadResult *vad,
    const NoisePsdConfig *config
);

/* Free heap-owned arrays in NoisePsdEstimate. */
void noise_psd_estimate_free(NoisePsdEstimate *estimate);

#endif

