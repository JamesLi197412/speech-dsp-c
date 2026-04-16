//
// Created by James Li on 10.04.26.
//

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <errno.h>
#include <limits.h>
#include <sys/stat.h>

#include "../include/io.h"
#include "../include/framing.h"

#define DR_FLAC_IMPLEMENTATION
#include "../include/dr_flac.h"

/*
 * NOTE: audio_free, audio_load_flac_mono_f32, audio_print_summary, and
 * audio_write_wav_mono_s16 were previously marked static.  static limits
 * a symbol to its own translation unit, making it invisible to the linker
 * for any other .c file that includes io.h.  The static keyword has been
 * removed from all functions declared in io.h.
 *
 * clampf_local, write_u16_le, and write_u32_le remain static because they
 * are implementation details not exposed in the header.
 */

/* -------------------------------------------------------------------------
 * Internal helpers — intentionally static.
 * ---------------------------------------------------------------------- */
static float clampf_local(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

/* Little-endian writers for WAV */
static int write_u16_le(FILE *fp, uint16_t value) {
    unsigned char b[2];
    b[0] = (unsigned char)(value & 0xFF);
    b[1] = (unsigned char)((value >> 8) & 0xFF);
    return fwrite(b, 1, 2, fp) == 2;
}

static int write_u32_le(FILE *fp, uint32_t value) {
    unsigned char b[4];
    b[0] = (unsigned char)(value & 0xFF);
    b[1] = (unsigned char)((value >> 8) & 0xFF);
    b[2] = (unsigned char)((value >> 16) & 0xFF);
    b[3] = (unsigned char)((value >> 24) & 0xFF);
    return fwrite(b, 1, 4, fp) == 4;
}

static int path_exists(const char *path) {
    struct stat st;
    return path != NULL && stat(path, &st) == 0;
}

static int build_project_path(
    char *out,
    size_t out_size,
    const char *prefix,
    const char *relative_path
) {
    int written;

    if (!out || !prefix || !relative_path || out_size == 0) {
        return 0;
    }

    written = snprintf(out, out_size, "%s%s", prefix, relative_path);
    return written > 0 && (size_t)written < out_size;
}

static int resolve_project_prefix(
    const char *input_relative_path,
    char *prefix_out,
    size_t prefix_out_size
) {
    const char *candidates[] = {"", "../../"};
    char candidate_path[PATH_MAX];
    size_t i;

    if (!input_relative_path || !prefix_out || prefix_out_size == 0) {
        return 0;
    }

    for (i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        if (!build_project_path(
                candidate_path,
                sizeof(candidate_path),
                candidates[i],
                input_relative_path)) {
            continue;
        }

        if (path_exists(candidate_path)) {
            snprintf(prefix_out, prefix_out_size, "%s", candidates[i]);
            return 1;
        }
    }

    prefix_out[0] = '\0';
    return 0;
}


/* -------------------------------------------------------------------------
 * Public API — static removed to match declarations in io.h.
 * ---------------------------------------------------------------------- */

void audio_free(AudioBuffer *audio) {
    if (audio && audio->samples) {
        free(audio->samples);
        audio->samples = NULL;
        audio->sample_rate = 0;
        audio->num_samples = 0;
    }
}

/* Read FLAC -> float PCM -> mono */
AudioBuffer audio_load_flac_mono_f32(const char *path) {
    AudioBuffer out = {0};

    unsigned int  channels     = 0;
    unsigned int  sample_rate  = 0;
    drflac_uint64 total_frames = 0;

    float *decoded = drflac_open_file_and_read_pcm_frames_f32(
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
        for (uint64_t i = 0; i < total_frames; ++i) {
            float sum = 0.0f;
            for (unsigned int ch = 0; ch < channels; ++ch) {
                sum += decoded[i * channels + ch];
            }
            out.samples[i] = sum / (float)channels;
        }
    }

    drflac_free(decoded, NULL);
    return out;
}

void audio_print_summary(const AudioBuffer *audio, const char *label) {
    if (!audio || !audio->samples || audio->num_samples == 0) {
        printf("%s: empty audio\n", label);
        return;
    }

    float    sum_sq = 0.0f;
    float    peak   = 0.0f;

    for (uint64_t i = 0; i < audio->num_samples; ++i) {
        float x  = audio->samples[i];
        sum_sq  += x * x;
        float ax = fabsf(x);
        if (ax > peak) peak = ax;
    }

    float rms      = sqrtf(sum_sq / (float)audio->num_samples);
    float duration = (float)audio->num_samples / (float)audio->sample_rate;

    printf("%s\n", label);
    printf("  sample_rate : %u Hz\n",            audio->sample_rate);
    printf("  num_samples : %llu\n",              (unsigned long long)audio->num_samples);
    printf("  duration    : %.3f s\n",            duration);
    printf("  rms         : %.6f\n",              rms);
    printf("  peak        : %.6f\n",              peak);
}

/* Write mono float samples to 16-bit PCM WAV */
int audio_write_wav_mono_s16(const char *path, const AudioBuffer *audio) {
    if (!audio || !audio->samples || audio->num_samples == 0) {
        fprintf(stderr, "No audio data to write.\n");
        return 0;
    }

    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "Failed to open output WAV: %s\n", path);
        return 0;
    }

    const uint16_t num_channels    = 1;
    const uint16_t bits_per_sample = 16;
    const uint32_t byte_rate       = audio->sample_rate * num_channels * (bits_per_sample / 8);
    const uint16_t block_align     = num_channels * (bits_per_sample / 8);
    const uint32_t data_bytes      = (uint32_t)(audio->num_samples * block_align);
    const uint32_t riff_size       = 36u + data_bytes;

    if (fwrite("RIFF", 1, 4, fp) != 4 ||
        !write_u32_le(fp, riff_size)       ||
        fwrite("WAVE", 1, 4, fp) != 4      ||
        fwrite("fmt ", 1, 4, fp) != 4      ||
        !write_u32_le(fp, 16)              ||   /* PCM fmt chunk size */
        !write_u16_le(fp, 1)               ||   /* PCM format tag     */
        !write_u16_le(fp, num_channels)    ||
        !write_u32_le(fp, audio->sample_rate) ||
        !write_u32_le(fp, byte_rate)       ||
        !write_u16_le(fp, block_align)     ||
        !write_u16_le(fp, bits_per_sample) ||
        fwrite("data", 1, 4, fp) != 4      ||
        !write_u32_le(fp, data_bytes)) {
        fclose(fp);
        fprintf(stderr, "Failed while writing WAV header.\n");
        return 0;
    }

    for (uint64_t i = 0; i < audio->num_samples; ++i) {
        float   x = clampf_local(audio->samples[i], -1.0f, 1.0f);
        int16_t s = (int16_t)lrintf(x * 32767.0f);
        if (!write_u16_le(fp, (uint16_t)s)) {
            fclose(fp);
            fprintf(stderr, "Failed while writing WAV samples.\n");
            return 0;
        }
    }

    fclose(fp);
    return 1;
}


/* -------------------------------------------------------------------------
 * Program entry point.

int main(void) {
    const char *input_relative_path = "data/librispeech/LibriSpeech/dev-clean/2428/83699/2428-83699-0000.flac";
    const char *output_dir_relative = "data/processed";
    const char *output_relative_path = "data/processed/2428-83699-0000.wav";
    char project_prefix[PATH_MAX];
    char input_path[PATH_MAX];
    char output_dir[PATH_MAX];
    char output_path[PATH_MAX];

    if (!resolve_project_prefix(
            input_relative_path,
            project_prefix,
            sizeof(project_prefix))) {
        fprintf(stderr,
                "Failed to locate project data directory. "
                "Tried paths relative to the repo root and native/src.\n");
        return 1;
    }

    if (!build_project_path(
            input_path,
            sizeof(input_path),
            project_prefix,
            input_relative_path) ||
        !build_project_path(
            output_dir,
            sizeof(output_dir),
            project_prefix,
            output_dir_relative) ||
        !build_project_path(
            output_path,
            sizeof(output_path),
            project_prefix,
            output_relative_path)) {
        fprintf(stderr, "Failed to build project-relative paths.\n");
        return 1;
    }


    if (mkdir(output_dir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "Failed to create output directory: %s\n", output_dir);
        return 1;
    }

    AudioBuffer audio = audio_load_flac_mono_f32(input_path);
    if (!audio.samples) {
        return 1;
    }

    Frames frames = framing_slice(
        audio.samples,
        (size_t)audio.num_samples,
        400,
        160
    );

    float window[400];
    window_hamming(window, 400);
    framing_apply_window_inplace(&frames, window);

    audio_print_summary(&audio, "Decoded audio");

    if (!audio_write_wav_mono_s16(output_path, &audio)) {
        frames_free(&frames);
        audio_free(&audio);
        return 1;
    }

    printf("Wrote WAV: %s\n", output_path);

    frames_free(&frames);
    audio_free(&audio);
    return 0;
}
----------------------------------------------------------------------
*/

