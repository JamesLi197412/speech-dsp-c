/**
 * framing.h
 *
 * Signal framing and windowing utilities for audio DSP.
 *
 * Provides:
 *   - Frames type                   : flat 2-D matrix [num_frames x frame_length]
 *   - frames_free()                 : release memory owned by a Frames object
 *   - framing_num_frames()          : how many frames a signal produces
 *   - framing_slice()               : segment a signal into overlapping frames
 *   - framing_frame_start()         : sample index at which a given frame begins
 *   - framing_overlap_ratio()       : overlap fraction between consecutive frames
 *   - framing_copy_frame()          : copy one frame into a caller-supplied buffer
 *   - window_hann()                 : fill a buffer with a Hann window
 *   - window_hamming()              : fill a buffer with a Hamming window
 *   - framing_apply_window_inplace(): multiply every frame by a window vector
 */

#ifndef FRAMING_H
#define FRAMING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * Types
 * ---------------------------------------------------------------------- */

/**
 * Frames
 *
 * A flat row-major matrix of shape [num_frames x frame_length].
 * Memory is owned by this struct and must be released with frames_free().
 *
 * Layout:
 *   data[i * frame_length + j]  = sample j of frame i
 */
typedef struct {
    float  *data;          /**< Heap-allocated sample buffer               */
    size_t  num_frames;    /**< Number of frames (rows)                    */
    size_t  frame_length;  /**< Samples per frame (columns)                */
    size_t  hop_length;    /**< Shift in samples between consecutive frames */
} Frames;

/* -------------------------------------------------------------------------
 * Lifecycle
 * ---------------------------------------------------------------------- */

/**
 * frames_free
 *
 * Release heap memory owned by @p frames and reset all fields to zero/NULL.
 * Safe to call on a zero-initialised struct.
 *
 * @param frames  Pointer to the Frames object to free.
 */
void frames_free(Frames *frames);

/* -------------------------------------------------------------------------
 * Framing
 * ---------------------------------------------------------------------- */

/**
 * framing_num_frames
 *
 * Compute the number of frames needed to cover a signal of @p num_samples
 * samples with the given @p frame_length and @p hop_length.
 *
 * The last frame is zero-padded if it extends past the signal boundary.
 *
 * @param num_samples   Length of the input signal in samples.
 * @param frame_length  Number of samples per frame.
 * @param hop_length    Number of samples to advance between frames.
 * @return              Number of frames, or 0 on invalid input.
 */
size_t framing_num_frames(
    size_t num_samples,
    size_t frame_length,
    size_t hop_length
);

/**
 * framing_slice
 *
 * Segment @p samples into overlapping frames.
 *
 * Each frame starts at sample index  i * hop_length.
 * If a frame extends past the end of the signal it is zero-padded.
 *
 * The returned Frames object owns its memory; call frames_free() when done.
 *
 * @param samples       Input waveform (mono, linear PCM).
 * @param num_samples   Number of input samples.
 * @param frame_length  Number of samples per frame.
 * @param hop_length    Hop size between consecutive frames.
 * @return              Frames object; .data is NULL on failure.
 */
Frames framing_slice(
    const float *samples,
    size_t       num_samples,
    size_t       frame_length,
    size_t       hop_length
);

/**
 * framing_frame_start
 *
 * Return the sample index at which frame @p frame_index begins.
 *
 * @param frames       Pointer to a valid Frames object.
 * @param frame_index  Zero-based frame index.
 * @return             Start sample index, or 0 on invalid input.
 */
size_t framing_frame_start(const Frames *frames, size_t frame_index);

/**
 * framing_overlap_ratio
 *
 * Return the fraction of each frame that overlaps with the previous one.
 *
 *   overlap_ratio = (frame_length - hop_length) / frame_length
 *
 * Example: frame_length=400, hop_length=160 -> 0.6 (60% overlap).
 *
 * @param frames  Pointer to a valid Frames object.
 * @return        Overlap ratio in [0, 1), or 0.0 on invalid input.
 */
float framing_overlap_ratio(const Frames *frames);

/**
 * framing_copy_frame
 *
 * Copy frame @p frame_index from @p frames into the caller-supplied buffer
 * @p dst of length @p dst_length.
 *
 * @param frames       Source Frames object.
 * @param frame_index  Zero-based frame index.
 * @param dst          Destination buffer.
 * @param dst_length   Capacity of @p dst in samples.
 * @return             1 on success, 0 on failure.
 */
int framing_copy_frame(
    const Frames *frames,
    size_t        frame_index,
    float        *dst,
    size_t        dst_length
);

/* -------------------------------------------------------------------------
 * Window functions
 * ---------------------------------------------------------------------- */

/**
 * window_hann
 *
 * Fill @p window with a Hann window of length @p length:
 *
 *   w[n] = 0.5 - 0.5 * cos(2*pi*n / (N-1)),  n = 0 .. N-1
 *
 * @param window  Output buffer (must hold at least @p length floats).
 * @param length  Window length in samples.
 */
void window_hann(float *window, size_t length);

/**
 * window_hamming
 *
 * Fill @p window with a Hamming window of length @p length:
 *
 *   w[n] = 0.54 - 0.46 * cos(2*pi*n / (N-1)),  n = 0 .. N-1
 *
 * @param window  Output buffer (must hold at least @p length floats).
 * @param length  Window length in samples.
 */
void window_hamming(float *window, size_t length);

/**
 * framing_apply_window_inplace
 *
 * Multiply every sample of every frame by the corresponding window
 * coefficient (element-wise, in-place):
 *
 *   frames[i][j] *= window[j]   for all i, j
 *
 * @param frames  Frames object to modify in place.
 * @param window  Window coefficients; must have length >= frame_length.
 */
void framing_apply_window_inplace(Frames *frames, const float *window);

#ifdef __cplusplus
}
#endif

#endif /* FRAMING_H */