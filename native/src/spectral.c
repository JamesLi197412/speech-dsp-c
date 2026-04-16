#include "../include/spectral.h"

#include <math.h>
#include <stdlib.h>

static ComplexSpectrogram complex_spectrogram_make(size_t num_frames, size_t fft_size) {
    ComplexSpectrogram spec;
    spec.data = NULL;
    spec.num_frames = 0;
    spec.fft_size = 0;
    spec.num_bins = 0;

    if (num_frames == 0 || fft_size == 0) {
        return spec;
    }

    spec.data = (Complex32 *)calloc(num_frames * fft_size, sizeof(Complex32));
    if (!spec.data) {
        return spec;
    }

    spec.num_frames = num_frames;
    spec.fft_size = fft_size;
    spec.num_bins = (fft_size / 2u) + 1u;
    return spec;
}

static Spectrogram power_spectrogram_make(size_t num_frames, size_t fft_size) {
    Spectrogram spec;
    size_t num_bins = (fft_size / 2u) + 1u;

    spec.data = NULL;
    spec.num_frames = 0;
    spec.num_bins = 0;
    spec.fft_size = 0;

    if (num_frames == 0 || fft_size == 0) {
        return spec;
    }

    spec.data = (float *)calloc(num_frames * num_bins, sizeof(float));
    if (!spec.data) {
        return spec;
    }

    spec.num_frames = num_frames;
    spec.num_bins = num_bins;
    spec.fft_size = fft_size;
    return spec;
}

static PowerSpectrum power_spectrum_make(size_t num_bins) {
    PowerSpectrum psd;
    psd.data = NULL;
    psd.num_bins = 0;

    if (num_bins == 0) {
        return psd;
    }

    psd.data = (float *)calloc(num_bins, sizeof(float));
    if (!psd.data) {
        return psd;
    }

    psd.num_bins = num_bins;
    return psd;
}

static void kahan_add(float value, float *sum, float *compensation) {
    float y = value - *compensation;
    float t = *sum + y;
    *compensation = (t - *sum) - y;
    *sum = t;
}

static float window_power_mean(const float *window, size_t window_length) {
    float sum = 0.0f;
    float compensation = 0.0f;
    size_t i;

    if (!window || window_length == 0) {
        return 1.0f;
    }

    for (i = 0; i < window_length; ++i) {
        kahan_add(window[i] * window[i], &sum, &compensation);
    }

    return sum / (float)window_length;
}

static size_t mirrored_gain_bin(size_t fft_bin, size_t fft_size) {
    size_t nyquist = fft_size / 2u;
    if (fft_bin <= nyquist) {
        return fft_bin;
    }
    return fft_size - fft_bin;
}

static void spectrogram_apply_log_scale_inplace(
    Spectrogram *spec,
    float floor_value,
    int use_db
) {
    size_t i;
    size_t total;

    if (!spec || !spec->data) {
        return;
    }

    if (floor_value <= 0.0f) {
        floor_value = 1e-10f;
    }

    total = spec->num_frames * spec->num_bins;
    for (i = 0; i < total; ++i) {
        float x = spec->data[i];
        if (x < floor_value) {
            x = floor_value;
        }

        if (use_db) {
            spec->data[i] = 10.0f * log10f(x);
        } else {
            spec->data[i] = logf(x);
        }
    }
}

void complex_spectrogram_free(ComplexSpectrogram *spec) {
    if (!spec) {
        return;
    }

    free(spec->data);
    spec->data = NULL;
    spec->num_frames = 0;
    spec->fft_size = 0;
    spec->num_bins = 0;
}

void power_spectrum_free(PowerSpectrum *psd) {
    if (!psd) {
        return;
    }

    free(psd->data);
    psd->data = NULL;
    psd->num_bins = 0;
}

ComplexSpectrogram stft_complex_from_frames(
    const Frames *frames,
    const FftPlan *plan,
    const float *analysis_window,
    size_t window_length
) {
    ComplexSpectrogram spec = {0};
    size_t frame_index;

    if (!frames || !frames->data || !plan) {
        return spec;
    }

    if (frames->num_frames == 0 || frames->frame_length == 0 || plan->fft_size == 0) {
        return spec;
    }

    if (frames->frame_length > plan->fft_size) {
        return spec;
    }

    if (analysis_window && window_length < frames->frame_length) {
        return spec;
    }

    spec = complex_spectrogram_make(frames->num_frames, plan->fft_size);
    if (!spec.data) {
        return spec;
    }

    for (frame_index = 0; frame_index < frames->num_frames; ++frame_index) {
        const float *frame = frames->data + frame_index * frames->frame_length;
        Complex32 *dst = spec.data + frame_index * spec.fft_size;

        if (!fft_real_forward(
                frame,
                frames->frame_length,
                analysis_window,
                window_length,
                dst,
                plan)) {
            complex_spectrogram_free(&spec);
            return spec;
        }
    }

    return spec;
}

Spectrogram power_spectrogram_from_complex(const ComplexSpectrogram *spec) {
    Spectrogram power = {0};
    size_t frame_index;

    if (!spec || !spec->data || spec->num_frames == 0 || spec->fft_size == 0) {
        return power;
    }

    power = power_spectrogram_make(spec->num_frames, spec->fft_size);
    if (!power.data) {
        return power;
    }

    for (frame_index = 0; frame_index < spec->num_frames; ++frame_index) {
        const Complex32 *frame_spec = spec->data + frame_index * spec->fft_size;
        float *dst = power.data + frame_index * power.num_bins;

        fft_power_spectrum_half(frame_spec, spec->fft_size, dst);
    }

    return power;
}

PowerSpectrum welch_psd_from_power_spectrogram(
    const Spectrogram *spec,
    const float *analysis_window,
    size_t window_length
) {
    PowerSpectrum psd = {0};
    float window_correction;
    size_t k;
    size_t t;

    if (!spec || !spec->data || spec->num_frames == 0 || spec->num_bins == 0) {
        return psd;
    }

    psd = power_spectrum_make(spec->num_bins);
    if (!psd.data) {
        return psd;
    }

    window_correction = window_power_mean(analysis_window, window_length);
    if (window_correction <= 1e-8f) {
        window_correction = 1.0f;
    }

    for (k = 0; k < spec->num_bins; ++k) {
        float sum = 0.0f;
        float compensation = 0.0f;

        for (t = 0; t < spec->num_frames; ++t) {
            float value = spec->data[t * spec->num_bins + k];
            kahan_add(value, &sum, &compensation);
        }

        psd.data[k] = (sum / (float)spec->num_frames) / window_correction;
    }

    return psd;
}

void spectrogram_log_power_inplace(Spectrogram *spec, float floor_value) {
    spectrogram_apply_log_scale_inplace(spec, floor_value, 0);
}

void spectrogram_to_db_inplace(Spectrogram *spec, float floor_value) {
    spectrogram_apply_log_scale_inplace(spec, floor_value, 1);
}

void spectral_subtraction_gain_from_noisy_and_noise_psd(
    const PowerSpectrum *noisy_psd,
    const PowerSpectrum *noise_psd,
    float *gain_out,
    size_t gain_length
) {
    size_t k;
    size_t usable_bins;

    if (!noisy_psd || !noise_psd || !gain_out || !noisy_psd->data || !noise_psd->data) {
        return;
    }

    usable_bins = noisy_psd->num_bins;
    if (noise_psd->num_bins < usable_bins) {
        usable_bins = noise_psd->num_bins;
    }
    if (gain_length < usable_bins) {
        usable_bins = gain_length;
    }

    for (k = 0; k < usable_bins; ++k) {
        float noisy = noisy_psd->data[k];
        float noise = noise_psd->data[k];
        float clean_est = noisy - noise;

        if (clean_est < 0.0f) {
            clean_est = 0.0f;
        }

        gain_out[k] = clean_est / (noisy + 1e-8f);
    }
}

void wiener_gain_from_noisy_and_noise_psd(
    const PowerSpectrum *noisy_psd,
    const PowerSpectrum *noise_psd,
    float *gain_out,
    size_t gain_length
) {
    size_t k;
    size_t usable_bins;

    if (!noisy_psd || !noise_psd || !gain_out || !noisy_psd->data || !noise_psd->data) {
        return;
    }

    usable_bins = noisy_psd->num_bins;
    if (noise_psd->num_bins < usable_bins) {
        usable_bins = noise_psd->num_bins;
    }
    if (gain_length < usable_bins) {
        usable_bins = gain_length;
    }

    for (k = 0; k < usable_bins; ++k) {
        float noisy = noisy_psd->data[k];
        float noise = noise_psd->data[k];
        float posterior_snr;
        float priori_snr;

        if (noise < 1e-8f) {
            noise = 1e-8f;
        }

        posterior_snr = noisy / noise;
        priori_snr = posterior_snr - 1.0f;

        if (priori_snr < 0.0f) {
            priori_snr = 0.0f;
        }

        gain_out[k] = priori_snr / (1.0f + priori_snr);
    }
}

void apply_gain_to_complex_spectrogram_inplace(
    ComplexSpectrogram *spec,
    const float *gain,
    size_t gain_length
) {
    size_t t;
    size_t k;

    if (!spec || !spec->data || !gain || spec->fft_size == 0) {
        return;
    }

    for (t = 0; t < spec->num_frames; ++t) {
        Complex32 *frame = spec->data + t * spec->fft_size;

        for (k = 0; k < spec->fft_size; ++k) {
            size_t gbin = mirrored_gain_bin(k, spec->fft_size);

            if (gbin < gain_length) {
                frame[k].re *= gain[gbin];
                frame[k].im *= gain[gbin];
            }
        }
    }
}

int istft_overlap_add(
    const ComplexSpectrogram *spec,
    const FftPlan *plan,
    size_t frame_length,
    size_t hop_length,
    const float *synthesis_window,
    size_t window_length,
    float **output,
    size_t *output_length
) {
    float *signal = NULL;
    float *normalization = NULL;
    Complex32 *scratch = NULL;
    size_t total_length;
    size_t frame_index;
    size_t n;

    if (!spec || !spec->data || !plan || !output || !output_length) {
        return 0;
    }

    if (spec->num_frames == 0 || spec->fft_size == 0 || frame_length == 0 || hop_length == 0) {
        return 0;
    }

    if (plan->fft_size != spec->fft_size) {
        return 0;
    }

    if (frame_length > spec->fft_size) {
        return 0;
    }

    if (synthesis_window && window_length < frame_length) {
        return 0;
    }

    total_length = hop_length * (spec->num_frames - 1u) + frame_length;

    signal = (float *)calloc(total_length, sizeof(float));
    if (!signal) {
        return 0;
    }

    normalization = (float *)calloc(total_length, sizeof(float));
    if (!normalization) {
        free(signal);
        return 0;
    }

    scratch = (Complex32 *)malloc(spec->fft_size * sizeof(Complex32));
    if (!scratch) {
        free(signal);
        free(normalization);
        return 0;
    }

    for (frame_index = 0; frame_index < spec->num_frames; ++frame_index) {
        const Complex32 *src = spec->data + frame_index * spec->fft_size;
        size_t start = frame_index * hop_length;

        for (n = 0; n < spec->fft_size; ++n) {
            scratch[n] = src[n];
        }

        if (!fft_complex_inplace(scratch, plan, 1)) {
            free(signal);
            free(normalization);
            free(scratch);
            return 0;
        }

        for (n = 0; n < frame_length; ++n) {
            float sample = scratch[n].re;
            float weight = 1.0f;

            if (synthesis_window) {
                weight = synthesis_window[n];
                sample *= weight;
            }

            signal[start + n] += sample;
            normalization[start + n] += weight * weight;
        }
    }

    for (n = 0; n < total_length; ++n) {
        if (normalization[n] > 1e-8f) {
            signal[n] /= normalization[n];
        }
    }

    free(normalization);
    free(scratch);

    *output = signal;
    *output_length = total_length;
    return 1;
}

