import math
from typing import Optional, Tuple

import tensorflow as tf

from speech.config import FrontendConfig, ModelConfig, SpecAugmentConfig


def lengths_to_mask(lengths: tf.Tensor, max_length: Optional[tf.Tensor] = None) -> tf.Tensor:
    lengths = tf.cast(lengths, tf.int32)
    if max_length is None:
        max_length = tf.reduce_max(lengths)
    return tf.sequence_mask(lengths, maxlen=max_length)


def compute_feature_lengths(lengths: tf.Tensor, hop_length: int) -> tf.Tensor:
    lengths = tf.cast(lengths, tf.int32)
    return tf.maximum(1, tf.math.floordiv(lengths, hop_length) + 1)


def _subsample_length(lengths: tf.Tensor) -> tf.Tensor:
    lengths = tf.math.floordiv(lengths - 1, 2) + 1
    return tf.maximum(lengths, 1)


class FeedForwardModule(tf.keras.layers.Layer):
    def __init__(self, dim: int, expansion: int, dropout: float) -> None:
        super().__init__()
        hidden_dim = dim * expansion
        self.norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.linear1 = tf.keras.layers.Dense(hidden_dim)
        self.linear2 = tf.keras.layers.Dense(dim)
        self.dropout = tf.keras.layers.Dropout(dropout)

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = self.norm(x)
        x = self.linear1(x)
        x = tf.nn.swish(x)
        x = self.dropout(x, training=training)
        x = self.linear2(x)
        return self.dropout(x, training=training)


class SelfAttentionModule(tf.keras.layers.Layer):
    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=max(1, dim // num_heads),
            dropout=dropout,
        )
        self.dropout = tf.keras.layers.Dropout(dropout)

    def call(
        self,
        x: tf.Tensor,
        padding_mask: Optional[tf.Tensor],
        training: bool = False,
    ) -> tf.Tensor:
        normalized = self.norm(x)
        attention_mask = None
        if padding_mask is not None:
            attention_mask = tf.logical_and(
                padding_mask[:, :, tf.newaxis],
                padding_mask[:, tf.newaxis, :],
            )
        attended = self.attention(
            normalized,
            normalized,
            attention_mask=attention_mask,
            training=training,
        )
        return self.dropout(attended, training=training)


class ConvolutionModule(tf.keras.layers.Layer):
    def __init__(self, dim: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.pointwise_in = tf.keras.layers.Conv1D(dim * 2, kernel_size=1, padding="same")
        self.depthwise = tf.keras.layers.DepthwiseConv1D(
            kernel_size=kernel_size,
            padding="same",
        )
        self.batch_norm = tf.keras.layers.BatchNormalization()
        self.pointwise_out = tf.keras.layers.Conv1D(dim, kernel_size=1, padding="same")
        self.dropout = tf.keras.layers.Dropout(dropout)

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = self.norm(x)
        x = self.pointwise_in(x)
        left, right = tf.split(x, num_or_size_splits=2, axis=-1)
        x = left * tf.nn.sigmoid(right)
        x = self.depthwise(x)
        x = self.batch_norm(x, training=training)
        x = tf.nn.swish(x)
        x = self.pointwise_out(x)
        return self.dropout(x, training=training)


class ConformerBlock(tf.keras.layers.Layer):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ff_expansion: int,
        conv_kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.ffn1 = FeedForwardModule(dim, ff_expansion, dropout)
        self.self_attention = SelfAttentionModule(dim, num_heads, dropout)
        self.convolution = ConvolutionModule(dim, conv_kernel_size, dropout)
        self.ffn2 = FeedForwardModule(dim, ff_expansion, dropout)
        self.final_norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)

    def call(
        self,
        x: tf.Tensor,
        padding_mask: Optional[tf.Tensor],
        training: bool = False,
    ) -> tf.Tensor:
        x = x + 0.5 * self.ffn1(x, training=training)
        x = x + self.self_attention(x, padding_mask, training=training)
        x = x + self.convolution(x, training=training)
        x = x + 0.5 * self.ffn2(x, training=training)
        return self.final_norm(x)


class SinusoidalPositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.dim = dim
        self.dropout = tf.keras.layers.Dropout(dropout)

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        length = tf.shape(x)[1]
        position = tf.cast(tf.range(length)[:, tf.newaxis], x.dtype)
        div_term = tf.exp(
            tf.cast(tf.range(0, self.dim, 2), x.dtype)
            * (-math.log(10000.0) / float(self.dim))
        )

        angles = position * div_term[tf.newaxis, :]
        sin = tf.sin(angles)
        cos = tf.cos(angles)
        positional_encoding = tf.reshape(
            tf.stack([sin, cos], axis=-1),
            [length, -1],
        )[:, : self.dim]

        return self.dropout(x + positional_encoding[tf.newaxis, :, :], training=training)


class Conv2dSubsampling(tf.keras.layers.Layer):
    def __init__(self, output_dim: int, channels: int) -> None:
        super().__init__()
        self.conv1 = tf.keras.layers.Conv2D(
            filters=channels,
            kernel_size=3,
            strides=2,
            padding="same",
            activation="relu",
        )
        self.conv2 = tf.keras.layers.Conv2D(
            filters=channels,
            kernel_size=3,
            strides=2,
            padding="same",
            activation="relu",
        )
        self.projection = tf.keras.layers.Dense(output_dim)

    def call(
        self,
        x: tf.Tensor,
        lengths: tf.Tensor,
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        x = x[:, :, :, tf.newaxis]
        x = self.conv1(x)
        x = self.conv2(x)

        batch_size = tf.shape(x)[0]
        time_steps = tf.shape(x)[1]
        channels = tf.shape(x)[2] * tf.shape(x)[3]
        x = tf.reshape(x, [batch_size, time_steps, channels])
        x = self.projection(x)

        lengths = _subsample_length(_subsample_length(tf.cast(lengths, tf.int32)))
        lengths = tf.minimum(lengths, tf.shape(x)[1])
        return x, lengths


class SpecAugmentLayer(tf.keras.layers.Layer):
    def __init__(self, config: SpecAugmentConfig) -> None:
        super().__init__()
        self.config = config

    def call(
        self,
        features: tf.Tensor,
        lengths: tf.Tensor,
        training: bool = False,
    ) -> tf.Tensor:
        if not training:
            return features
        lengths = tf.cast(lengths, tf.int32)

        def _augment_single(args):
            feature, valid_length = args
            time_steps = tf.shape(feature)[0]
            num_bins = tf.shape(feature)[1]
            valid_length = tf.clip_by_value(valid_length, 0, time_steps)
            mask = tf.ones_like(feature)

            for _ in range(self.config.time_masks):
                max_width = tf.minimum(
                    tf.constant(self.config.time_mask_width, dtype=tf.int32),
                    tf.maximum(valid_length - 1, 0),
                )
                width = tf.random.uniform([], 0, max_width + 1, dtype=tf.int32)
                start_limit = tf.maximum(valid_length - width + 1, 1)
                start = tf.random.uniform([], 0, start_limit, dtype=tf.int32)
                end = start + width
                keep = tf.logical_or(
                    tf.range(time_steps) < start,
                    tf.range(time_steps) >= end,
                )
                mask = mask * tf.cast(keep[:, tf.newaxis], feature.dtype)

            for _ in range(self.config.freq_masks):
                max_width = tf.minimum(
                    tf.constant(self.config.freq_mask_width, dtype=tf.int32),
                    tf.maximum(num_bins - 1, 0),
                )
                width = tf.random.uniform([], 0, max_width + 1, dtype=tf.int32)
                start_limit = tf.maximum(num_bins - width + 1, 1)
                start = tf.random.uniform([], 0, start_limit, dtype=tf.int32)
                end = start + width
                keep = tf.logical_or(
                    tf.range(num_bins) < start,
                    tf.range(num_bins) >= end,
                )
                mask = mask * tf.cast(keep[tf.newaxis, :], feature.dtype)

            valid_mask = tf.sequence_mask(valid_length, maxlen=time_steps, dtype=feature.dtype)
            return feature * mask * valid_mask[:, tf.newaxis]

        return tf.map_fn(
            _augment_single,
            (features, lengths),
            fn_output_signature=tf.TensorSpec(shape=(None, None), dtype=features.dtype),
        )


class LogMelFrontend(tf.keras.layers.Layer):
    def __init__(
        self,
        config: FrontendConfig,
        specaugment_config: Optional[SpecAugmentConfig] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.specaugment = (
            SpecAugmentLayer(specaugment_config) if specaugment_config is not None else None
        )
        self.mel_filterbank = tf.signal.linear_to_mel_weight_matrix(
            num_mel_bins=config.n_mels,
            num_spectrogram_bins=(config.n_fft // 2) + 1,
            sample_rate=config.sample_rate,
            lower_edge_hertz=config.f_min,
            upper_edge_hertz=config.f_max,
            dtype=tf.float32,
        )

    def build(self, input_shape) -> None:
        del input_shape
        super().build(None)

    def call(
        self,
        waveforms: tf.Tensor,
        lengths: tf.Tensor,
        training: bool = False,
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        if waveforms.shape.rank == 1:
            waveforms = waveforms[tf.newaxis, :]

        waveforms = tf.cast(waveforms, tf.float32)
        lengths = tf.cast(lengths, tf.int32)

        if self.config.normalize_waveform:
            scale = tf.reduce_max(tf.abs(waveforms), axis=1, keepdims=True)
            waveforms = waveforms / tf.maximum(scale, 1e-8)

        if training and self.config.dither > 0.0:
            waveforms = waveforms + self.config.dither * tf.random.normal(tf.shape(waveforms))

        if self.config.preemphasis > 0.0:
            first = waveforms[:, :1]
            rest = waveforms[:, 1:] - (self.config.preemphasis * waveforms[:, :-1])
            waveforms = tf.concat([first, rest], axis=1)

        pad = self.config.win_length // 2
        waveforms = tf.pad(waveforms, [[0, 0], [pad, pad]])

        stft = tf.signal.stft(
            waveforms,
            frame_length=self.config.win_length,
            frame_step=self.config.hop_length,
            fft_length=self.config.n_fft,
            window_fn=tf.signal.hann_window,
            pad_end=False,
        )
        power_spectrum = tf.math.square(tf.abs(stft))
        features = tf.tensordot(power_spectrum, self.mel_filterbank, axes=[[2], [0]])
        features = tf.math.log(tf.maximum(features, self.config.log_floor))

        feature_lengths = compute_feature_lengths(lengths, self.config.hop_length)
        feature_lengths = tf.minimum(feature_lengths, tf.shape(features)[1])

        if self.config.cmvn:
            features = self._apply_utterance_cmvn(features, feature_lengths)

        if training and self.specaugment is not None:
            features = self.specaugment(features, feature_lengths, training=training)

        padding_mask = tf.cast(
            lengths_to_mask(feature_lengths, tf.shape(features)[1]),
            features.dtype,
        )
        features = features * padding_mask[:, :, tf.newaxis]
        return features, feature_lengths

    def _apply_utterance_cmvn(
        self,
        features: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
        mask = tf.cast(
            lengths_to_mask(lengths, tf.shape(features)[1]),
            features.dtype,
        )[:, :, tf.newaxis]
        count = tf.maximum(tf.reduce_sum(mask, axis=1, keepdims=True), 1.0)
        mean = tf.reduce_sum(features * mask, axis=1, keepdims=True) / count
        variance = tf.reduce_sum(tf.square((features - mean) * mask), axis=1, keepdims=True) / count
        normalized = (features - mean) / tf.sqrt(tf.maximum(variance, 1e-5))
        return normalized * mask


class SpeechRecognitionCTC(tf.keras.Model):
    def __init__(
        self,
        frontend_config: FrontendConfig,
        specaugment_config: Optional[SpecAugmentConfig],
        model_config: ModelConfig,
        vocab_size: int,
    ) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(frontend_config, specaugment_config)
        self.subsampling = Conv2dSubsampling(
            output_dim=model_config.encoder_dim,
            channels=model_config.conv_subsampling_channels,
        )
        self.position = SinusoidalPositionalEncoding(model_config.encoder_dim, model_config.dropout)
        self.blocks = [
            ConformerBlock(
                dim=model_config.encoder_dim,
                num_heads=model_config.num_heads,
                ff_expansion=model_config.ff_expansion,
                conv_kernel_size=model_config.conv_kernel_size,
                dropout=model_config.dropout,
            )
            for _ in range(model_config.num_layers)
        ]
        self.output_norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.classifier = tf.keras.layers.Dense(vocab_size)

    def call(
        self,
        waveforms: tf.Tensor,
        waveform_lengths: tf.Tensor,
        training: bool = False,
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        features, feature_lengths = self.frontend(
            waveforms,
            waveform_lengths,
            training=training,
        )
        x, output_lengths = self.subsampling(features, feature_lengths)
        x = self.position(x, training=training)

        valid_mask = lengths_to_mask(output_lengths, tf.shape(x)[1])
        valid_mask_float = tf.cast(valid_mask[:, :, tf.newaxis], x.dtype)
        for block in self.blocks:
            x = block(x, valid_mask, training=training)
            x = x * valid_mask_float

        x = self.output_norm(x)
        logits = self.classifier(x)
        return logits, output_lengths
