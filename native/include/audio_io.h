/* native/include/audio_io.h */

#ifndef AUDIO_IO_H
#define AUDIO_IO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AudioBuffer
 *
 * Heap-owned mono floating-point PCM buffer.
 * Samples are expected to be in approximately [-1.0, 1.0].
 */
typedef struct {
 float *samples;
 uint32_t sample_rate;
 uint64_t num_samples;
} AudioBuffer;

/*
 * Free the sample buffer owned by an AudioBuffer and reset fields.
 * Safe to call on a zero-initialized struct.
 */
void audio_free(AudioBuffer *audio);

/*
 * Decode a FLAC file to mono float PCM.
 *
 * Behavior:
 * - mono input is copied directly
 * - multi-channel input is downmixed by averaging channels
 *
 * Returns:
 * - populated AudioBuffer on success
 * - { .samples = NULL, ... } on failure
 */
AudioBuffer audio_load_flac_mono_f32(const char *path);

/*
 * Write a mono float PCM signal to 16-bit PCM WAV.
 *
 * Returns:
 * - 1 on success
 * - 0 on failure
 */
int audio_write_wav_mono_s16(const char *path, const AudioBuffer *audio);

/*
 * Print a small diagnostic summary:
 * - sample rate
 * - sample count
 * - duration
 * - RMS
 * - peak
 */
void audio_print_summary(const AudioBuffer *audio, const char *label);

#ifdef __cplusplus
}
#endif

#endif /* AUDIO_IO_H */
