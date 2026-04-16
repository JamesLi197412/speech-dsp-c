//
// Created by James Li on 12.04.26.
//
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include "io.h"
#include "framing.h"
#include "fft.h"
#include "spectral.h"
#include "vad.h"
#include "noise_psd.h"
#include "wiener.h"

static size_t min_size(size_t a, size_t b) {
    return (a < b) ? a : b;
}

int main(void) {
    const char *input_path =
        "data/librispeech/LibriSpeech/dev-clean/2428/83699/2428-83699-0000.flac";
    const char *output_path =
        "data/processed/2428-83699-0000_enhanced.wav";

    const size_t frame_length = 400;   /* 25 ms at 16 kHz */
    const size_t hop_length = 160;     /* 10 ms at 16 kHz */
    const size_t fft_size = 512;

    int ok = 0;

    AudioBuffer noisy = {0};
    AudioBuffer enhanced = {0};

    Frames frames = {0};
    float *window = NULL;

    FftPlan plan = {0};
    ComplexSpectrogram noisy_stft = {0};
    Spectrogram noisy_power = {0};

    VadConfig vad_cfg;
    VadResult vad = {0};

    NoisePsdConfig noise_cfg;
    NoisePsdEstimate noise_est = {0};

    WienerConfig wiener_cfg;
    GainMatrix gain = {0};

    float *enhanced_signal = NULL;
    size_t enhanced_length = 0;
    size_t trimmed_length = 0;

    noisy = audio_load_flac_mono_f32(input_path);
    if (!noisy.samples) {
        fprintf(stderr, "Failed to load input audio.\n");
        goto cleanup;
    }

    audio_print_summary(&noisy, "Input audio");

    frames = framing_slice(
        noisy.samples,
        (size_t)noisy.num_samples,
        frame_length,
        hop_length
    );
    if (!frames.data) {
        fprintf(stderr, "framing_slice failed.\n");
        goto cleanup;
    }

    window = (float *)calloc(frame_length, sizeof(float));
    if (!window) {
        fprintf(stderr, "Failed to allocate analysis window.\n");
        goto cleanup;
    }
    window_hamming(window, frame_length);

    vad_cfg = vad_default_config_16k();
    vad = vad_run_adaptive_energy_zcr(&frames, &vad_cfg);
    if (!vad.speech) {
        fprintf(stderr, "vad_run_adaptive_energy_zcr failed.\n");
        goto cleanup;
    }

    if (!fft_plan_init(&plan, fft_size)) {
        fprintf(stderr, "fft_plan_init failed.\n");
        goto cleanup;
    }

    noisy_stft = stft_complex_from_frames(
        &frames,
        &plan,
        window,
        frame_length
    );
    if (!noisy_stft.data) {
        fprintf(stderr, "stft_complex_from_frames failed.\n");
        goto cleanup;
    }

    noisy_power = power_spectrogram_from_complex(&noisy_stft);
    if (!noisy_power.data) {
        fprintf(stderr, "power_spectrogram_from_complex failed.\n");
        goto cleanup;
    }

    noise_cfg = noise_psd_default_config();
    noise_est = noise_psd_estimate_from_vad(
        &noisy_power,
        &vad,
        &noise_cfg
    );
    if (!noise_est.track) {
        fprintf(stderr, "noise_psd_estimate_from_vad failed.\n");
        goto cleanup;
    }

    wiener_cfg = wiener_default_config();
    wiener_cfg.decision_directed_alpha = 0.96f;
    wiener_cfg.gain_floor = 0.05f;
    wiener_cfg.noise_overestimation = 1.1f;
    wiener_cfg.use_decision_directed = 1;

    gain = wiener_gain_matrix_from_noise_estimate(
        &noisy_power,
        &noise_est,
        &wiener_cfg
    );
    if (!gain.data) {
        fprintf(stderr, "wiener_gain_matrix_from_noise_estimate failed.\n");
        goto cleanup;
    }

    /* This is the key step:
       noisy complex STFT x Wiener gain = enhanced STFT */
    apply_gain_matrix_to_complex_spectrogram_inplace(&noisy_stft, &gain);

    if (!istft_overlap_add(
            &noisy_stft,
            &plan,
            frame_length,
            hop_length,
            window,
            frame_length,
            &enhanced_signal,
            &enhanced_length)) {
        fprintf(stderr, "istft_overlap_add failed.\n");
        goto cleanup;
    }

    enhanced.samples = enhanced_signal;
    enhanced.sample_rate = noisy.sample_rate;

    trimmed_length = min_size(enhanced_length, (size_t)noisy.num_samples);
    enhanced.num_samples = (uint64_t)trimmed_length;

    audio_print_summary(&enhanced, "Enhanced audio");

    if (!audio_write_wav_mono_s16(output_path, &enhanced)) {
        fprintf(stderr, "Failed to write enhanced WAV.\n");
        goto cleanup;
    }

    printf("Wrote enhanced WAV: %s\n", output_path);
    ok = 1;

cleanup:
    gain_matrix_free(&gain);
    noise_psd_estimate_free(&noise_est);
    vad_result_free(&vad);
    spectrogram_free(&noisy_power);
    complex_spectrogram_free(&noisy_stft);
    fft_plan_free(&plan);

    free(window);
    frames_free(&frames);

    audio_free(&enhanced);
    audio_free(&noisy);

    return ok ? 0 : 1;
}
