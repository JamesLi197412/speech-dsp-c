//
// Created by James Li on 12.04.26.
//
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../include/framing.h"
#include "../include/fft.h"
#include "../include/filterbank.h"
#include "../include/mfcc.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int main(void) {
    const size_t sample_rate = 16000;
    const size_t num_samples = 16000;
    const size_t frame_length = 400;
    const size_t hop_length = 160;
    const size_t fft_size = 512;
    const size_t num_mels = 40;
    const size_t num_ceps = 13;

    float *signal = NULL;
    float *window = NULL;
    Frames frames = {0};
    FftPlan plan = {0};
    Spectrogram spec = {0};
    Filterbank fb = {0};
    FeatureMatrix log_mel = {0};
    DctMatrix dct = {0};
    FeatureMatrix mfcc = {0};

    size_t n;

    signal = (float *)calloc(num_samples, sizeof(float));
    window = (float *)calloc(frame_length, sizeof(float));
    if (!signal || !window) {
        fprintf(stderr, "Allocation failed.\n");
        free(signal);
        free(window);
        return 1;
    }

    for (n = 0; n < num_samples; ++n) {
        float t = (float)n / (float)sample_rate;
        signal[n] =
            0.6f * sinf(2.0f * (float)M_PI * 440.0f * t) +
            0.3f * sinf(2.0f * (float)M_PI * 880.0f * t);
    }

    frames = framing_slice(signal, num_samples, frame_length, hop_length);
    if (!frames.data) {
        fprintf(stderr, "framing_slice failed.\n");
        free(signal);
        free(window);
        return 1;
    }

    window_hamming(window, frame_length);

    if (!fft_plan_init(&plan, fft_size)) {
        fprintf(stderr, "fft_plan_init failed.\n");
        frames_free(&frames);
        free(signal);
        free(window);
        return 1;
    }

    spec = stft_power_from_frames(&frames, &plan, window, frame_length);
    if (!spec.data) {
        fprintf(stderr, "stft_power_from_frames failed.\n");
        fft_plan_free(&plan);
        frames_free(&frames);
        free(signal);
        free(window);
        return 1;
    }

    fb = mel_filterbank_create(fft_size, (float)sample_rate, num_mels, 20.0f, 7600.0f);
    if (!fb.weights) {
        fprintf(stderr, "mel_filterbank_create failed.\n");
        spectrogram_free(&spec);
        fft_plan_free(&plan);
        frames_free(&frames);
        free(signal);
        free(window);
        return 1;
    }

    log_mel = mel_energies_from_spectrogram(&spec, &fb);
    if (!log_mel.data) {
        fprintf(stderr, "mel_energies_from_spectrogram failed.\n");
        filterbank_free(&fb);
        spectrogram_free(&spec);
        fft_plan_free(&plan);
        frames_free(&frames);
        free(signal);
        free(window);
        return 1;
    }

    log_compress_inplace(&log_mel, 1e-10f);

    dct = dct_type2_create(num_mels, num_ceps);
    if (!dct.data) {
        fprintf(stderr, "dct_type2_create failed.\n");
        feature_matrix_free(&log_mel);
        filterbank_free(&fb);
        spectrogram_free(&spec);
        fft_plan_free(&plan);
        frames_free(&frames);
        free(signal);
        free(window);
        return 1;
    }

    mfcc = mfcc_from_log_mel(&log_mel, &dct);
    if (!mfcc.data) {
        fprintf(stderr, "mfcc_from_log_mel failed.\n");
        dct_matrix_free(&dct);
        feature_matrix_free(&log_mel);
        filterbank_free(&fb);
        spectrogram_free(&spec);
        fft_plan_free(&plan);
        frames_free(&frames);
        free(signal);
        free(window);
        return 1;
    }

    cmvn_inplace(&mfcc);

    printf("Frames: %zu\n", frames.num_frames);
    printf("Spectrogram: %zu x %zu\n", spec.num_frames, spec.num_bins);
    printf("Log-mel: %zu x %zu\n", log_mel.num_frames, log_mel.num_dims);
    printf("MFCC: %zu x %zu\n", mfcc.num_frames, mfcc.num_dims);

    if (mfcc.num_frames > 0) {
        size_t c;
        printf("First MFCC frame:\n");
        for (c = 0; c < mfcc.num_dims; ++c) {
            printf("  c[%zu] = %.6f\n", c, mfcc.data[c]);
        }
    }

    feature_matrix_free(&mfcc);
    dct_matrix_free(&dct);
    feature_matrix_free(&log_mel);
    filterbank_free(&fb);
    spectrogram_free(&spec);
    fft_plan_free(&plan);
    frames_free(&frames);
    free(signal);
    free(window);

    return 0;
}
