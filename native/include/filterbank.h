//
// Created by James Li on 10.04.26.
//

/* native/include/filterbank.h */
#ifndef FILTERBANK_H
#define FILTERBANK_H

#include <stddef.h>
#include "fft.h"

typedef struct {
    float *data;          /* row-major: num_frames x num_dims */
    size_t num_frames;
    size_t num_dims;
} FeatureMatrix;

typedef struct {
    float *weights;       /* row-major: num_filters x num_bins */
    size_t num_filters;
    size_t num_bins;      /* should match fft_size / 2 + 1 */
    float sample_rate;
    float fmin;
    float fmax;
} Filterbank;

FeatureMatrix feature_matrix_make(size_t num_frames, size_t num_dims);
void feature_matrix_free(FeatureMatrix *features);

Filterbank mel_filterbank_create(
    size_t fft_size,
    float sample_rate,
    size_t num_filters,
    float fmin,
    float fmax
);

void filterbank_free(Filterbank *fb);

FeatureMatrix mel_energies_from_spectrogram(
    const Spectrogram *spec,
    const Filterbank *fb
);

/* Natural-log compression: y = ln(max(x, floor_value)) */
void log_compress_inplace(FeatureMatrix *features, float floor_value);

/* Optional convenience helper: y = 10 * log10(max(x, floor_value)) */
void db_compress_inplace(FeatureMatrix *features, float floor_value);

#endif

