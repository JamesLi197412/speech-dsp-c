#include "../include/fft.h"

#include <math.h>
#include <stdlib.h>

#ifndef FFT_PI
#define FFT_PI 3.14159265f
#endif

static int fft_is_power_of_two(size_t n) {
    return n != 0 && (n & (n - 1)) == 0;
}

static size_t fft_reverse_bits(size_t value, size_t num_bits) {
    size_t reversed = 0;
    size_t bit;

    for (bit = 0; bit < num_bits; ++bit) {
        reversed = (reversed << 1u) | (value & 1u);
        value >>= 1u;
    }

    return reversed;
}

static Spectrogram spectrogram_make(size_t num_frames, size_t fft_size) {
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

int fft_plan_init(FftPlan *plan, size_t fft_size) {
    size_t stage_count = 0;
    size_t k;

    if (!plan || !fft_is_power_of_two(fft_size) || fft_size < 2) {
        return 0;
    }

    plan->fft_size = 0;
    plan->num_stages = 0;
    plan->twiddles = NULL;
    plan->bit_reverse = NULL;

    {
        size_t n = fft_size;
        while (n > 1u) {
            ++stage_count;
            n >>= 1u;
        }
    }

    plan->twiddles = (Complex32 *)malloc((fft_size / 2u) * sizeof(Complex32));
    if (!plan->twiddles) {
        return 0;
    }

    plan->bit_reverse = (size_t *)malloc(fft_size * sizeof(size_t));
    if (!plan->bit_reverse) {
        free(plan->twiddles);
        plan->twiddles = NULL;
        return 0;
    }

    for (k = 0; k < fft_size / 2u; ++k) {
        float angle = -2.0f * FFT_PI * (float)k / (float)fft_size;
        plan->twiddles[k].re = cosf(angle);
        plan->twiddles[k].im = sinf(angle);
    }

    for (k = 0; k < fft_size; ++k) {
        plan->bit_reverse[k] = fft_reverse_bits(k, stage_count);
    }

    plan->fft_size = fft_size;
    plan->num_stages = stage_count;
    return 1;
}

void fft_plan_free(FftPlan *plan) {
    if (!plan) {
        return;
    }

    free(plan->twiddles);
    free(plan->bit_reverse);

    plan->twiddles = NULL;
    plan->bit_reverse = NULL;
    plan->fft_size = 0;
    plan->num_stages = 0;
}

void spectrogram_free(Spectrogram *spec) {
    if (!spec) {
        return;
    }

    free(spec->data);
    spec->data = NULL;
    spec->num_frames = 0;
    spec->num_bins = 0;
    spec->fft_size = 0;
}

int fft_complex_inplace(Complex32 *buffer, const FftPlan *plan, int inverse) {
    size_t i;
    size_t len;

    if (!buffer || !plan || !plan->twiddles || !plan->bit_reverse || plan->fft_size == 0) {
        return 0;
    }

    for (i = 0; i < plan->fft_size; ++i) {
        size_t j = plan->bit_reverse[i];
        if (j > i) {
            Complex32 tmp = buffer[i];
            buffer[i] = buffer[j];
            buffer[j] = tmp;
        }
    }

    for (len = 2; len <= plan->fft_size; len <<= 1u) {
        size_t half = len >> 1u;
        size_t twiddle_step = plan->fft_size / len;
        size_t start;

        for (start = 0; start < plan->fft_size; start += len) {
            size_t k;
            for (k = 0; k < half; ++k) {
                size_t even_index = start + k;
                size_t odd_index = even_index + half;
                Complex32 tw = plan->twiddles[k * twiddle_step];
                Complex32 odd = buffer[odd_index];
                Complex32 t;
                Complex32 u = buffer[even_index];

                if (inverse) {
                    tw.im = -tw.im;
                }

                t.re = tw.re * odd.re - tw.im * odd.im;
                t.im = tw.re * odd.im + tw.im * odd.re;

                buffer[even_index].re = u.re + t.re;
                buffer[even_index].im = u.im + t.im;
                buffer[odd_index].re = u.re - t.re;
                buffer[odd_index].im = u.im - t.im;
            }
        }
    }

    if (inverse) {
        float scale = 1.0f / (float)plan->fft_size;
        for (i = 0; i < plan->fft_size; ++i) {
            buffer[i].re *= scale;
            buffer[i].im *= scale;
        }
    }

    return 1;
}

int fft_real_forward(
    const float *input,
    size_t input_length,
    const float *window,
    size_t window_length,
    Complex32 *spectrum,
    const FftPlan *plan
) {
    size_t i;

    if (!input || !spectrum || !plan || plan->fft_size == 0) {
        return 0;
    }

    if (input_length > plan->fft_size) {
        return 0;
    }

    if (window && window_length < input_length) {
        return 0;
    }

    for (i = 0; i < plan->fft_size; ++i) {
        spectrum[i].re = 0.0f;
        spectrum[i].im = 0.0f;
    }

    for (i = 0; i < input_length; ++i) {
        float sample = input[i];
        if (window) {
            sample *= window[i];
        }
        spectrum[i].re = sample;
    }

    return fft_complex_inplace(spectrum, plan, 0);
}

void fft_power_spectrum_half(
    const Complex32 *spectrum,
    size_t fft_size,
    float *power_out
) {
    size_t k;
    size_t num_bins;

    if (!spectrum || !power_out || fft_size == 0) {
        return;
    }

    num_bins = (fft_size / 2u) + 1u;
    for (k = 0; k < num_bins; ++k) {
        float re = spectrum[k].re;
        float im = spectrum[k].im;
        power_out[k] = re * re + im * im;
    }
}

Spectrogram stft_power_from_frames(
    const Frames *frames,
    const FftPlan *plan,
    const float *window,
    size_t window_length
) {
    Spectrogram spec = {0};
    Complex32 *scratch = NULL;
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

    if (window && window_length < frames->frame_length) {
        return spec;
    }

    spec = spectrogram_make(frames->num_frames, plan->fft_size);
    if (!spec.data) {
        return spec;
    }

    scratch = (Complex32 *)malloc(plan->fft_size * sizeof(Complex32));
    if (!scratch) {
        spectrogram_free(&spec);
        return spec;
    }

    for (frame_index = 0; frame_index < frames->num_frames; ++frame_index) {
        const float *frame = frames->data + frame_index * frames->frame_length;
        float *dst = spec.data + frame_index * spec.num_bins;

        if (!fft_real_forward(
                frame,
                frames->frame_length,
                window,
                window_length,
                scratch,
                plan)) {
            free(scratch);
            spectrogram_free(&spec);
            //spec.data = NULL;
            return spec;
        }

        fft_power_spectrum_half(scratch, plan->fft_size, dst);
    }

    free(scratch);
    return spec;
}
