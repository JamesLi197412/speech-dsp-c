//
// Created by James Li on 10.04.26.
//

#include "../include/framing.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/*
 * NOTE: Frames typedef is defined in framing.h — do NOT redefine it here.
 * Defining it in both places caused a "redefinition of typedef 'Frames'"
 * compiler error that prevented the project from linking.
 */


/* -------------------------------------------------------------------------
 * Internal helpers — kept static (not part of the public API).
 * ---------------------------------------------------------------------- */

/* Allocate frame matrix initialized to zero. */
static Frames frames_make(size_t num_frames, size_t frame_length, size_t hop_length) {
    Frames frames;
    frames.data = NULL;
    frames.num_frames = 0;
    frames.frame_length = 0;
    frames.hop_length = 0;

    if (num_frames == 0 || frame_length == 0) {
        return frames;
    }

    frames.data = (float *)calloc(num_frames * frame_length, sizeof(float));
    if (!frames.data) {
        return frames;
    }

    frames.num_frames = num_frames;
    frames.frame_length = frame_length;
    frames.hop_length = hop_length;
    return frames;
}

/* Mutable pointer to one frame row. */
static float *frames_row(Frames *frames, size_t frame_index) {
    if (!frames || !frames->data || frame_index >= frames->num_frames) {
        return NULL;
    }
    return frames->data + frame_index * frames->frame_length;
}

/* Const pointer to one frame row. */
static const float *frames_row_const(const Frames *frames, size_t frame_index) {
    if (!frames || !frames->data || frame_index >= frames->num_frames) {
        return NULL;
    }
    return frames->data + frame_index * frames->frame_length;
}

/* -------------------------------------------------------------------------
 * Public API — static removed so the linker can find these from io.c and
 * any other translation unit that includes framing.h.
 * ---------------------------------------------------------------------- */

/* Release frame memory. */
void frames_free(Frames *frames) {
    if (!frames) {
        return;
    }

    if (frames->data) {
        free(frames->data);
        frames->data = NULL;
    }

    frames->num_frames = 0;
    frames->frame_length = 0;
    frames->hop_length = 0;
}

/* Compute how many frames are needed.
 *
 * Example:
 *   signal length = 16000
 *   frame length  = 400
 *   hop length    = 160
 *
 * We start frames at:
 *   0, 160, 320, ...
 *
 * If the last frame runs past the end, we zero-pad it.
 */
size_t framing_num_frames(
    size_t num_samples,
    size_t frame_length,
    size_t hop_length
) {
    if (num_samples == 0 || frame_length == 0 || hop_length == 0) {
        return 0;
    }

    if (num_samples <= frame_length) {
        return 1;
    }

    return 1 + (num_samples - frame_length + hop_length - 1) / hop_length;
}

/* Frame a signal with zero-padding on the final frame.
 *
 * Input:
 *   samples       : waveform samples
 *   num_samples   : total number of samples
 *   frame_length  : samples per frame
 *   hop_length    : shift between consecutive frames
 *
 * Output:
 *   Frames matrix with shape [num_frames, frame_length]
 */
Frames framing_slice(
    const float *samples,
    size_t num_samples,
    size_t frame_length,
    size_t hop_length
) {
    size_t num_frames = framing_num_frames(num_samples, frame_length, hop_length);
    Frames frames = frames_make(num_frames, frame_length, hop_length);

    if (!samples || num_samples == 0 || !frames.data) {
        return frames;
    }

    for (size_t i = 0; i < num_frames; ++i) {
        size_t start = i * hop_length;
        float *dst = frames_row(&frames, i);

        for (size_t j = 0; j < frame_length; ++j) {
            size_t src_index = start + j;
            dst[j] = (src_index < num_samples) ? samples[src_index] : 0.0f;
        }
    }

    return frames;
}

/* Compute frame start sample index. */
size_t framing_frame_start(const Frames *frames, size_t frame_index) {
    if (!frames || frame_index >= frames->num_frames) {
        return 0;
    }
    return frame_index * frames->hop_length;
}

/* Compute overlap ratio.
 *
 * Example:
 *   frame_length = 400
 *   hop_length   = 160
 *   overlap      = 240
 *   overlap ratio = 240/400 = 0.6
 */
float framing_overlap_ratio(const Frames *frames) {
    if (!frames || frames->frame_length == 0) {
        return 0.0f;
    }

    if (frames->hop_length >= frames->frame_length) {
        return 0.0f;
    }

    return (float)(frames->frame_length - frames->hop_length) / (float)frames->frame_length;
}

/* Build Hann window.
 *
 * w[n] = 0.5 - 0.5 cos(2*pi*n/(N-1))
 */
void window_hann(float *window, size_t length) {
    if (!window || length == 0) {
        return;
    }

    if (length == 1) {
        window[0] = 1.0f;
        return;
    }

    for (size_t n = 0; n < length; ++n) {
        window[n] = 0.5f
                  - 0.5f * cosf((2.0f * (float)M_PI * (float)n) / (float)(length - 1));
    }
}

/* Build Hamming window.
 *
 * w[n] = 0.54 - 0.46 cos(2*pi*n/(N-1))
 */
void window_hamming(float *window, size_t length) {
    if (!window || length == 0) {
        return;
    }

    if (length == 1) {
        window[0] = 1.0f;
        return;
    }

    for (size_t n = 0; n < length; ++n) {
        window[n] = 0.54f
                  - 0.46f * cosf((2.0f * (float)M_PI * (float)n) / (float)(length - 1));
    }
}

/* Apply window to all frames in-place.
 *
 * Each frame sample is multiplied by the corresponding window sample.
 */
void framing_apply_window_inplace(Frames *frames, const float *window) {
    if (!frames || !frames->data || !window) {
        return;
    }

    for (size_t i = 0; i < frames->num_frames; ++i) {
        float *row = frames_row(frames, i);
        for (size_t j = 0; j < frames->frame_length; ++j) {
            row[j] *= window[j];
        }
    }
}

/* Copy one frame into an external buffer. */
int framing_copy_frame(
    const Frames *frames,
    size_t frame_index,
    float *dst,
    size_t dst_length
) {
    const float *src = frames_row_const(frames, frame_index);
    if (!src || !dst || dst_length < frames->frame_length) {
        return 0;
    }

    memcpy(dst, src, frames->frame_length * sizeof(float));
    return 1;
}


/* -------------------------------------------------------------------------
 * Standalone test entry point.
 *
 * Compiled only when FRAMING_STANDALONE_TEST is defined, e.g.:
 *   gcc -DFRAMING_STANDALONE_TEST framing.c -o framing_test -lm
 *
 * This guard fixes the "multiple definition of main" linker error that
 * occurred when framing.c and io.c were compiled together — both had an
 * unconditional main().
 * ---------------------------------------------------------------------- */
#ifdef FRAMING_STANDALONE_TEST

/* Debug helper: print first few samples of one frame. */
static void framing_print_frame(
    const Frames *frames,
    size_t frame_index,
    size_t max_samples_to_print
) {
    const float *row = frames_row_const(frames, frame_index);
    if (!row) {
        printf("Frame %zu not available.\n", frame_index);
        return;
    }

    printf("Frame %zu (start=%zu): ",
           frame_index,
           framing_frame_start(frames, frame_index));

    {
        size_t count = frames->frame_length;
        if (max_samples_to_print < count) {
            count = max_samples_to_print;
        }

        for (size_t i = 0; i < count; ++i) {
            printf("%.4f ", row[i]);
        }

        if (count < frames->frame_length) {
            printf("...");
        }
    }

    printf("\n");
}

int main(void) {
    const float samples[] = {
        0.0f, 0.1f, 0.2f, 0.3f,
        0.4f, 0.5f, 0.4f, 0.3f,
        0.2f, 0.1f, 0.0f, -0.1f,
        -0.2f, -0.3f, -0.2f, -0.1f
    };
    const size_t num_samples = sizeof(samples) / sizeof(samples[0]);

    const size_t frame_length = 8;
    const size_t hop_length = 4;

    Frames frames = framing_slice(samples, num_samples, frame_length, hop_length);
    if (!frames.data) {
        fprintf(stderr, "Failed to allocate frames.\n");
        return 1;
    }

    framing_print_frame(&frames, 0, 8);
    framing_print_frame(&frames, 1, 8);
    framing_print_frame(&frames, 2, 8);

    float *window = (float *)malloc(frame_length * sizeof(float));
    if (!window) {
        frames_free(&frames);
        return 1;
    }

    window_hamming(window, frame_length);
    framing_apply_window_inplace(&frames, window);

    printf("\nAfter Hamming window:\n");
    framing_print_frame(&frames, 0, 8);
    framing_print_frame(&frames, 1, 8);
    framing_print_frame(&frames, 2, 8);

    free(window);
    frames_free(&frames);
    return 0;
}

#endif /* FRAMING_STANDALONE_TEST */
