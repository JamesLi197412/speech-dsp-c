//
// Created by James Li on 10.04.26.
//

/* native/include/mfcc.h */
#ifndef MFCC_H
#define MFCC_H

#include <stddef.h>
#include "filterbank.h"

typedef struct {
    float *data;          /* row-major: output_dim x input_dim */
    size_t input_dim;
    size_t output_dim;
} DctMatrix;

DctMatrix dct_type2_create(size_t input_dim, size_t output_dim);
void dct_matrix_free(DctMatrix *dct);

FeatureMatrix mfcc_from_log_mel(
    const FeatureMatrix *log_mel,
    const DctMatrix *dct
);

/* Cepstral liftering: lifter = 0 means disabled. */
void lifter_inplace(FeatureMatrix *features, size_t lifter);

/* Utterance-level CMVN. */
void cmvn_inplace(FeatureMatrix *features);

#endif


