//
// Created by James Li on 10.04.26.
//

/* native/src/filterbank.c */
#include "../include/filterbank.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static float hz_to_mel(float hz) {
    return 2595.0f * log10f(1.0f + hz / 700.0f);
}

static float mel_to_hz(float mel) {
    return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

static float clampf_local(float x, float lo, float hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

FeatureMatrix feature_matrix_make(size_t num_frames, size_t num_dims) {
    FeatureMatrix features = {0};
    size_t total;

    if (num_frames == 0 || num_dims == 0) {
        return features;
    }

    if (num_frames > SIZE_MAX / num_dims) {
        return features;
    }
    total = num_frames * num_dims;

    if (total > SIZE_MAX / sizeof(float)) {
        return features;
    }

    features.data = (float *)calloc(total, sizeof(float));
    if (!features.data) {
        return features;
    }

    features.num_frames = num_frames;
    features.num_dims = num_dims;
    return features;
}

void feature_matrix_free(FeatureMatrix *features) {
    if (!features) {
        return;
    }

    free(features->data);
    features->data = NULL;
    features->num_frames = 0;
    features->num_dims = 0;
}

Filterbank mel_filterbank_create(
    size_t fft_size,
    float sample_rate,
    size_t num_filters,
    float fmin,
    float fmax
) {
    Filterbank fb = {0};
    float *edges_hz = NULL;
    float nyquist_hz;
    float mel_min;
    float mel_max;
    size_t m;
    size_t k;

    if (fft_size == 0 || sample_rate <= 0.0f || num_filters == 0) {
        return fb;
    }

    nyquist_hz = 0.5f * sample_rate;
    fmin = clampf_local(fmin, 0.0f, nyquist_hz);
    fmax = clampf_local(fmax, 0.0f, nyquist_hz);

    if (fmax <= fmin) {
        return fb;
    }

    fb.num_bins = (fft_size / 2) + 1;
    fb.num_filters = num_filters;
    fb.sample_rate = sample_rate;
    fb.fmin = fmin;
    fb.fmax = fmax;

    if (num_filters > SIZE_MAX / fb.num_bins) {
        filterbank_free(&fb);
        return fb;
    }

    fb.weights = (float *)calloc(num_filters * fb.num_bins, sizeof(float));
    if (!fb.weights) {
        filterbank_free(&fb);
        return fb;
    }

    edges_hz = (float *)calloc(num_filters + 2, sizeof(float));
    if (!edges_hz) {
        filterbank_free(&fb);
        return fb;
    }

    mel_min = hz_to_mel(fmin);
    mel_max = hz_to_mel(fmax);

    for (m = 0; m < num_filters + 2; ++m) {
        float alpha = (float)m / (float)(num_filters + 1);
        float mel = mel_min + alpha * (mel_max - mel_min);
        edges_hz[m] = mel_to_hz(mel);
    }

    for (m = 0; m < num_filters; ++m) {
        float left_hz = edges_hz[m];
        float center_hz = edges_hz[m + 1];
        float right_hz = edges_hz[m + 2];
        float area_norm;

        if (center_hz <= left_hz || right_hz <= center_hz) {
            continue;
        }

        /* Slaney-style area normalization helps keep wide filters from
           dominating just because they cover more bins. */
        area_norm = 2.0f / (right_hz - left_hz);

        for (k = 0; k < fb.num_bins; ++k) {
            float bin_hz = ((float)k * sample_rate) / (float)fft_size;
            float w = 0.0f;

            if (bin_hz >= left_hz && bin_hz <= right_hz) {
                if (bin_hz <= center_hz) {
                    w = (bin_hz - left_hz) / (center_hz - left_hz);
                } else {
                    w = (right_hz - bin_hz) / (right_hz - center_hz);
                }

                if (w < 0.0f) {
                    w = 0.0f;
                }
            }

            fb.weights[m * fb.num_bins + k] = w * area_norm;
        }
    }

    free(edges_hz);
    return fb;
}

void filterbank_free(Filterbank *fb) {
    if (!fb) {
        return;
    }

    free(fb->weights);
    fb->weights = NULL;
    fb->num_filters = 0;
    fb->num_bins = 0;
    fb->sample_rate = 0.0f;
    fb->fmin = 0.0f;
    fb->fmax = 0.0f;
}

FeatureMatrix mel_energies_from_spectrogram(
    const Spectrogram *spec,
    const Filterbank *fb
) {
    FeatureMatrix features = {0};
    size_t t;
    size_t m;
    size_t k;

    if (!spec || !spec->data || !fb || !fb->weights) {
        return features;
    }

    if (spec->num_bins != fb->num_bins) {
        return features;
    }

    features = feature_matrix_make(spec->num_frames, fb->num_filters);
    if (!features.data) {
        return features;
    }

    for (t = 0; t < spec->num_frames; ++t) {
        for (m = 0; m < fb->num_filters; ++m) {
            float sum = 0.0f;

            for (k = 0; k < spec->num_bins; ++k) {
                float power = spec->data[t * spec->num_bins + k];
                float weight = fb->weights[m * fb->num_bins + k];
                sum += power * weight;
            }

            features.data[t * features.num_dims + m] = sum;
        }
    }

    return features;
}

void log_compress_inplace(FeatureMatrix *features, float floor_value) {
    size_t i;
    size_t total;

    if (!features || !features->data) {
        return;
    }

    if (floor_value <= 0.0f) {
        floor_value = 1e-10f;
    }

    total = features->num_frames * features->num_dims;
    for (i = 0; i < total; ++i) {
        float x = features->data[i];
        if (x < floor_value) {
            x = floor_value;
        }
        features->data[i] = logf(x);
    }
}

void db_compress_inplace(FeatureMatrix *features, float floor_value) {
    size_t i;
    size_t total;

    if (!features || !features->data) {
        return;
    }

    if (floor_value <= 0.0f) {
        floor_value = 1e-10f;
    }

    total = features->num_frames * features->num_dims;
    for (i = 0; i < total; ++i) {
        float x = features->data[i];
        if (x < floor_value) {
            x = floor_value;
        }
        features->data[i] = 10.0f * log10f(x);
    }
}

