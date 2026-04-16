//
// Created by James Li on 13.04.26.
//

/* native/src/audio_io.c */
#include "../include/audio_io.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DR_FLAC_IMPLEMENTATION
#include "../include/dr_flac.h"

/*
 * Internal helpers stay static because they are not part of the public API.
 * Only the functions declared in io.h should be externally visible.
 */

static float clampf_local(float x, float lo, float hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

static int write_u16_le(FILE *fp, uint16_t value) {
    unsigned char b[2];
    b[0] = (unsigned char)(value & 0xFFu);
    b[1] = (unsigned char)((value >> 8u) & 0xFFu);
    return fwrite(b, 1, 2, fp) == 2;
}

static int write_u32_le(FILE *fp, uint32_t value) {
    unsigned char b[4];
    b[0] = (unsigned char)(value & 0xFFu);
    b[1] = (unsigned char)((value >> 8u) & 0xFFu);
    b[2] = (unsigned char)((value >> 16u) & 0xFFu);
    b[3] = (unsigned char)((value >> 24u) & 0xFFu);
    return fwrite(b, 1, 4, fp) == 4;
}

void audio_free(AudioBuffer *audio) {
    if (!audio) {
        return;
    }

    free(audio->samples);
    audio->samples = NULL;
    audio->sample_rate = 0;
    audio->num_samples = 0;
}

AudioBuffer audio_load_flac_mono_f32(const char *path) {
    AudioBuffer out = {0};

    unsigned int channels = 0;
    unsigned int sample_rate = 0;
    drflac_uint64 total_frames = 0;
    float *decoded = NULL;
    uint64_t i;

    if (!path) {
        fprintf(stderr, "audio_load_flac_mono_f32: path is NULL.\n");
        return out;
    }

    decoded = drflac_open_file_and_read_pcm_frames_f32(
        path,
        &channels,
        &sample_rate,
        &total_frames,
        NULL
    );

    if (!decoded) {
        fprintf(stderr, "Failed to decode FLAC: %s\n", path);
        return out;
    }

    if (channels == 0 || total_frames == 0) {
        fprintf(stderr, "Decoded FLAC is empty or invalid: %s\n", path);
        drflac_free(decoded, NULL);
        return out;
    }

    out.samples = (float *)malloc((size_t)total_frames * sizeof(float));
    if (!out.samples) {
        fprintf(stderr, "Out of memory while allocating audio buffer.\n");
        drflac_free(decoded, NULL);
        return out;
    }

    out.sample_rate = (uint32_t)sample_rate;
    out.num_samples = (uint64_t)total_frames;

    if (channels == 1) {
        memcpy(out.samples, decoded, (size_t)total_frames * sizeof(float));
    } else {
        for (i = 0; i < (uint64_t)total_frames; ++i) {
            float sum = 0.0f;
            unsigned int ch;

            for (ch = 0; ch < channels; ++ch) {
                sum += decoded[i * channels + ch];
            }

            out.samples[i] = sum / (float)channels;
        }
    }

    drflac_free(decoded, NULL);
    return out;
}

void audio_print_summary(const AudioBuffer *audio, const char *label) {
    float sum_sq = 0.0f;
    float peak = 0.0f;
    float rms;
    float duration_sec;
    uint64_t i;

    if (!audio || !audio->samples || audio->num_samples == 0 || audio->sample_rate == 0) {
        printf("%s: empty audio\n", label ? label : "Audio");
        return;
    }

    for (i = 0; i < audio->num_samples; ++i) {
        float x = audio->samples[i];
        float ax = fabsf(x);

        sum_sq += x * x;
        if (ax > peak) {
            peak = ax;
        }
    }

    rms = sqrtf(sum_sq / (float)audio->num_samples);
    duration_sec = (float)audio->num_samples / (float)audio->sample_rate;

    printf("%s\n", label ? label : "Audio");
    printf("  sample_rate : %u Hz\n", audio->sample_rate);
    printf("  num_samples : %llu\n", (unsigned long long)audio->num_samples);
    printf("  duration    : %.3f s\n", duration_sec);
    printf("  rms         : %.6f\n", rms);
    printf("  peak        : %.6f\n", peak);
}

int audio_write_wav_mono_s16(const char *path, const AudioBuffer *audio) {
    FILE *fp = NULL;
    const uint16_t num_channels = 1;
    const uint16_t bits_per_sample = 16;
    uint16_t block_align;
    uint32_t byte_rate;
    uint32_t data_bytes;
    uint32_t riff_size;
    uint64_t i;

    if (!path) {
        fprintf(stderr, "audio_write_wav_mono_s16: path is NULL.\n");
        return 0;
    }

    if (!audio || !audio->samples || audio->num_samples == 0 || audio->sample_rate == 0) {
        fprintf(stderr, "No audio data to write.\n");
        return 0;
    }

    block_align = (uint16_t)(num_channels * (bits_per_sample / 8u));
    byte_rate = audio->sample_rate * (uint32_t)block_align;

    /* Classic RIFF/WAV uses a 32-bit data chunk size. */
    if (audio->num_samples > (uint64_t)(UINT32_MAX / block_align)) {
        fprintf(stderr, "WAV file too large for standard RIFF format: %s\n", path);
        return 0;
    }

    data_bytes = (uint32_t)(audio->num_samples * block_align);
    riff_size = 36u + data_bytes;

    fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "Failed to open output WAV: %s\n", path);
        return 0;
    }

    if (fwrite("RIFF", 1, 4, fp) != 4 ||
        !write_u32_le(fp, riff_size) ||
        fwrite("WAVE", 1, 4, fp) != 4 ||
        fwrite("fmt ", 1, 4, fp) != 4 ||
        !write_u32_le(fp, 16u) ||
        !write_u16_le(fp, 1u) ||
        !write_u16_le(fp, num_channels) ||
        !write_u32_le(fp, audio->sample_rate) ||
        !write_u32_le(fp, byte_rate) ||
        !write_u16_le(fp, block_align) ||
        !write_u16_le(fp, bits_per_sample) ||
        fwrite("data", 1, 4, fp) != 4 ||
        !write_u32_le(fp, data_bytes)) {
        fclose(fp);
        fprintf(stderr, "Failed while writing WAV header: %s\n", path);
        return 0;
    }

    for (i = 0; i < audio->num_samples; ++i) {
        float x = clampf_local(audio->samples[i], -1.0f, 1.0f);
        int16_t s = (int16_t)lrintf(x * 32767.0f);

        if (!write_u16_le(fp, (uint16_t)s)) {
            fclose(fp);
            fprintf(stderr, "Failed while writing WAV samples: %s\n", path);
            return 0;
        }
    }

    fclose(fp);
    return 1;
}
