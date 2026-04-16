//
// Created by James Li on 13.04.26.
//

/* native/apps/analysis_main.c */

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

#include "io.h"
#include "framing.h"

static int ensure_directory_exists(const char *path) {
    if (!path) {
        return 0;
    }

    if (mkdir(path, 0755) == 0) {
        return 1;
    }

    if (errno == EEXIST) {
        return 1;
    }

    fprintf(stderr, "Failed to create output directory: %s\n", path);
    return 0;
}

int main(void) {
    const char *input_path =
        "data/librispeech/LibriSpeech/dev-clean/2428/83699/2428-83699-0000.flac";
    const char *output_dir =
        "data/processed";
    const char *output_path =
        "data/processed/2428-83699-0000.wav";

    const size_t frame_length = 400;   /* 25 ms at 16 kHz */
    const size_t hop_length = 160;     /* 10 ms at 16 kHz */

    int ok = 0;

    AudioBuffer audio = {0};
    Frames frames = {0};
    float *window = NULL;

    if (!ensure_directory_exists(output_dir)) {
        return 1;
    }

    audio = audio_load_flac_mono_f32(input_path);
    if (!audio.samples) {
        fprintf(stderr, "Failed to load FLAC input.\n");
        goto cleanup;
    }

    audio_print_summary(&audio, "Decoded audio");

    frames = framing_slice(
        audio.samples,
        (size_t)audio.num_samples,
        frame_length,
        hop_length
    );
    if (!frames.data) {
        fprintf(stderr, "framing_slice failed.\n");
        goto cleanup;
    }

    window = (float *)calloc(frame_length, sizeof(float));
    if (!window) {
        fprintf(stderr, "Failed to allocate window.\n");
        goto cleanup;
    }

    window_hamming(window, frame_length);
    framing_apply_window_inplace(&frames, window);

    printf("Frame analysis\n");
    printf("  num_frames   : %zu\n", frames.num_frames);
    printf("  frame_length : %zu samples\n", frames.frame_length);
    printf("  hop_length   : %zu samples\n", frames.hop_length);
    printf("  overlap      : %.2f %%\n", 100.0f * framing_overlap_ratio(&frames));

    if (frames.num_frames > 0) {
        printf("  first frame starts at sample: %zu\n",
               framing_frame_start(&frames, 0));
    }

    if (!audio_write_wav_mono_s16(output_path, &audio)) {
        fprintf(stderr, "Failed to write WAV output.\n");
        goto cleanup;
    }

    printf("Wrote WAV: %s\n", output_path);
    ok = 1;

cleanup:
    free(window);
    frames_free(&frames);
    audio_free(&audio);

    return ok ? 0 : 1;
}
