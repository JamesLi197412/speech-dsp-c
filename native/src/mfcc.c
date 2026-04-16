//
// Created by James Li on 10.04.26.
//

/* native/src/mfcc.c */
#include "../include/mfcc.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

DctMatrix dct_type2_create(size_t input_dim, size_t output_dim) {
    DctMatrix dct = {0};
    size_t k;
    size_t n;

    if (input_dim == 0 || output_dim == 0) {
        return dct;
    }

    if (output_dim > SIZE_MAX / input_dim) {
        return dct;
    }

    dct.data = (float *)calloc(output_dim * input_dim, sizeof(float));
    if (!dct.data) {
        return dct;
    }

    dct.input_dim = input_dim;
    dct.output_dim = output_dim;

    for (k = 0; k < output_dim; ++k) {
        float scale = (k == 0)
            ? sqrtf(1.0f / (float)input_dim)
            : sqrtf(2.0f / (float)input_dim);

        for (n = 0; n < input_dim; ++n) {
            dct.data[k * input_dim + n] =
                scale * cosf(
                    (float)M_PI * ((float)n + 0.5f) * (float)k / (float)input_dim
                );
        }
    }

    return dct;
}

void dct_matrix_free(DctMatrix *dct) {
    if (!dct) {
        return;
    }

    free(dct->data);
    dct->data = NULL;
    dct->input_dim = 0;
    dct->output_dim = 0;
}

FeatureMatrix mfcc_from_log_mel(
    const FeatureMatrix *log_mel,
    const DctMatrix *dct
) {
    FeatureMatrix mfcc = {0};
    size_t t;
    size_t c;
    size_t m;

    if (!log_mel || !log_mel->data || !dct || !dct->data) {
        return mfcc;
    }

    if (log_mel->num_dims != dct->input_dim) {
        return mfcc;
    }

    mfcc = feature_matrix_make(log_mel->num_frames, dct->output_dim);
    if (!mfcc.data) {
        return mfcc;
    }

    for (t = 0; t < log_mel->num_frames; ++t) {
        for (c = 0; c < dct->output_dim; ++c) {
            float sum = 0.0f;

            for (m = 0; m < dct->input_dim; ++m) {
                float x = log_mel->data[t * log_mel->num_dims + m];
                float basis = dct->data[c * dct->input_dim + m];
                sum += x * basis;
            }

            mfcc.data[t * mfcc.num_dims + c] = sum;
        }
    }

    return mfcc;
}

void lifter_inplace(FeatureMatrix *features, size_t lifter) {
    size_t t;
    size_t c;

    if (!features || !features->data || lifter == 0) {
        return;
    }

    for (c = 0; c < features->num_dims; ++c) {
        float lift = 1.0f + 0.5f * (float)lifter *
            sinf((float)M_PI * (float)c / (float)lifter);

        for (t = 0; t < features->num_frames; ++t) {
            features->data[t * features->num_dims + c] *= lift;
        }
    }
}

void cmvn_inplace(FeatureMatrix *features) {
    size_t d;
    size_t t;

    if (!features || !features->data || features->num_frames == 0 || features->num_dims == 0) {
        return;
    }

    for (d = 0; d < features->num_dims; ++d) {
        float mean = 0.0f;
        float m2 = 0.0f;
        float inv_std;
        float variance;

        for (t = 0; t < features->num_frames; ++t) {
            float x = features->data[t * features->num_dims + d];
            float delta = x - mean;
            mean += delta / (float)(t + 1);
            m2 += delta * (x - mean);
        }

        variance = m2 / (float)features->num_frames;
        inv_std = 1.0f / sqrtf(variance + 1e-8f);

        for (t = 0; t < features->num_frames; ++t) {
            float x = features->data[t * features->num_dims + d];
            features->data[t * features->num_dims + d] = (x - mean) * inv_std;
        }
    }
}
