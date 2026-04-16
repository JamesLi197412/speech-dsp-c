/**
 * io.h
 *
 * Audio I/O utilities: FLAC decode, WAV encode, mono down-mix.
 *
 * Provides:
 *   - AudioBuffer type               : heap-managed mono float PCM container
 *   - audio_free()                   : release heap memory owned by AudioBuffer
 *   - audio_load_flac_mono_f32()     : decode a FLAC file to mono float PCM
 *   - audio_write_wav_mono_s16()     : encode mono float PCM to 16-bit WAV
 *   - audio_print_summary()          : print RMS, peak, duration to stdout
 *
 * Dependencies:
 *   - dr_flac.h  (single-header FLAC decoder; define DR_FLAC_IMPLEMENTATION
 *                 in exactly one .c translation unit before including it)
 */

#ifndef IO_H
#define IO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * Types
 * ---------------------------------------------------------------------- */

/**
 * AudioBuffer
 *
 * Holds a mono, floating-point PCM signal normalised to [-1.0, 1.0].
 * Memory in `samples` is heap-allocated and owned by this struct;
 * release it with audio_free() when no longer needed.
 */
typedef struct {
    float    *samples;      /**< Mono samples in [-1, 1]       */
    uint32_t  sample_rate;  /**< Sampling frequency in Hz      */
    uint64_t  num_samples;  /**< Total number of mono samples  */
} AudioBuffer;

/* -------------------------------------------------------------------------
 * Lifecycle
 * ---------------------------------------------------------------------- */

/**
 * audio_free
 *
 * Release the sample buffer owned by @p audio and reset all fields.
 * Safe to call on a zero-initialised struct or after a failed load.
 *
 * @param audio  Pointer to the AudioBuffer to free.
 */
void audio_free(AudioBuffer *audio);

/* -------------------------------------------------------------------------
 * Input
 * ---------------------------------------------------------------------- */

/**
 * audio_load_flac_mono_f32
 *
 * Decode a FLAC file at @p path into a mono float PCM buffer.
 *
 * Multi-channel audio is down-mixed to mono by averaging all channels.
 * Samples are normalised to the range [-1.0, 1.0] by dr_flac.
 *
 * The returned AudioBuffer owns its memory; call audio_free() when done.
 *
 * @param path  Null-terminated path to the input FLAC file.
 * @return      Populated AudioBuffer on success; .samples is NULL on failure.
 */
AudioBuffer audio_load_flac_mono_f32(const char *path);

/* -------------------------------------------------------------------------
 * Output
 * ---------------------------------------------------------------------- */

/**
 * audio_write_wav_mono_s16
 *
 * Write the mono float PCM data in @p audio to a 16-bit PCM WAV file at
 * @p path.
 *
 * Samples are clamped to [-1.0, 1.0] then scaled to the int16_t range
 * before writing. The output file contains a standard RIFF/WAVE header
 * with a single "fmt " chunk (PCM, 1 channel) and a "data" chunk.
 *
 * @param path   Null-terminated path for the output WAV file.
 * @param audio  Source audio data to encode.
 * @return       1 on success, 0 on failure (error printed to stderr).
 */
int audio_write_wav_mono_s16(const char *path, const AudioBuffer *audio);

/* -------------------------------------------------------------------------
 * Diagnostics
 * ---------------------------------------------------------------------- */

/**
 * audio_print_summary
 *
 * Print a summary of @p audio to stdout, including:
 *   - sample rate (Hz)
 *   - number of samples
 *   - duration (seconds)
 *   - RMS amplitude
 *   - peak amplitude
 *
 * @param audio  AudioBuffer to summarise (may be NULL or empty).
 * @param label  Human-readable label printed as a header line.
 */
void audio_print_summary(const AudioBuffer *audio, const char *label);

#ifdef __cplusplus
}
#endif

#endif /* IO_H */