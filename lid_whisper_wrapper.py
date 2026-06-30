"""
Whisper + LoRA dialect/LID wrapper (adapted from tiantiaf/voxlect).

Used by Voxlect Indic LID and Code-Switched LoRA (IndicVoices) checkpoints on HF.
"""

from __future__ import annotations

import copy
import logging
import threading
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers.models.whisper.modeling_whisper as whisper
from huggingface_hub import PyTorchModelHubMixin
from torch import nn
from transformers import AutoFeatureExtractor, WhisperModel
from transformers.activations import ACT2FN

from lid_utils import LIDResult, parse_label_string, pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.lid.whisper-lora")

MAX_AUDIO_SAMPLES = 15 * 16_000

INDIC_SPOKEN_LABELS = [
    "assamese",
    "bengali",
    "bodo",
    "dogri",
    "english",
    "gujarati",
    "hindi",
    "kannada",
    "kashmiri",
    "konkani",
    "maithili",
    "malayalam",
    "manipuri",
    "marathi",
    "nepali",
    "odia",
    "punjabi",
    "sanskrit",
    "santali",
    "sindhi",
    "tamil",
    "telugu",
    "urdu",
]

_WHISPER_FEATURE_EXTRACTORS: dict[str, Any] = {}
_WHISPER_FEATURE_LOCK = threading.Lock()


class WhisperEncoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.embed_dim = config.d_model
        self.self_attn = whisper.WhisperAttention(
            embed_dim=self.embed_dim,
            num_heads=config.encoder_attention_heads,
            dropout=config.attention_dropout,
            config=config,
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)
        self.config = config

        if layer_idx > config.encoder_layers // 2 and config.finetune_method in {"lora", "combined"}:
            import loralib as lora

            self.fc1 = lora.Linear(self.embed_dim, config.encoder_ffn_dim, r=config.lora_rank)
            self.fc2 = lora.Linear(config.encoder_ffn_dim, self.embed_dim, r=config.lora_rank)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_head_mask: torch.Tensor,
        output_attentions: bool = False,
    ):
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        attn_out = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            layer_head_mask=layer_head_mask,
            output_attentions=output_attentions,
        )
        if isinstance(attn_out, tuple):
            hidden_states = attn_out[0]
            attn_weights = attn_out[1] if len(attn_out) > 1 else None
        else:
            hidden_states = attn_out
            attn_weights = None
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states
        residual = hidden_states

        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = nn.functional.dropout(hidden_states, p=self.activation_dropout, training=self.training)
        hidden_states = self.fc2(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states

        if hidden_states.dtype == torch.float16 and (
            torch.isinf(hidden_states).any() or torch.isnan(hidden_states).any()
        ):
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (attn_weights,)
        return outputs


class WhisperWrapper(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        pretrain_model: str = "whisper_large",
        output_class_num: int = 4,
        hidden_dim: int = 256,
        finetune_method: str = "lora",
        lora_rank: int = 16,
        freeze_params: bool = True,
        use_conv_output: bool = True,
        apply_gradient_reversal: bool = False,
        num_dataset: int = 4,
    ) -> None:
        super().__init__()
        self.pretrain_model = pretrain_model
        self.apply_gradient_reversal = apply_gradient_reversal
        self.use_conv_output = use_conv_output
        self.finetune_method = finetune_method

        feature_extractor_id, backbone_id, max_positions = _resolve_whisper_ids(pretrain_model)
        self.feature_extractor = _get_feature_extractor(feature_extractor_id)
        self.backbone_model = WhisperModel.from_pretrained(
            backbone_id,
            output_hidden_states=True,
            ignore_mismatched_sizes=True,
            max_source_positions=max_positions,
        )
        if pretrain_model != "whisper_medium":
            self.backbone_model.decoder = None

        self.embed_positions = copy.deepcopy(self.backbone_model.encoder.embed_positions.weight)
        self.embed_positions.requires_grad = False

        state_dict = self.backbone_model.state_dict()
        self.model_config = self.backbone_model.config
        self.model_config.finetune_method = finetune_method
        self.model_config.lora_rank = lora_rank

        if finetune_method == "lora":
            self.backbone_model.encoder.layers = nn.ModuleList(
                [
                    WhisperEncoderLayer(self.model_config, layer_idx)
                    for layer_idx in range(self.model_config.encoder_layers)
                ]
            )
            msg = self.backbone_model.load_state_dict(state_dict, strict=False)
        else:
            msg = None

        if freeze_params and finetune_method != "lora":
            for _, param in self.backbone_model.named_parameters():
                param.requires_grad = False
        elif freeze_params and finetune_method == "lora" and msg is not None:
            for name, param in self.backbone_model.named_parameters():
                param.requires_grad = name in msg.missing_keys

        self.model_seq = nn.Sequential(
            nn.Conv1d(self.model_config.hidden_size, hidden_dim, 1, padding=0),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Conv1d(hidden_dim, hidden_dim, 1, padding=0),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Conv1d(hidden_dim, hidden_dim, 1, padding=0),
        )

        if use_conv_output:
            num_layers = self.model_config.num_hidden_layers + 1
            self.weights = nn.Parameter(torch.ones(num_layers) / num_layers)
        else:
            num_layers = self.model_config.num_hidden_layers
            self.weights = nn.Parameter(torch.zeros(num_layers))

        self.out_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_class_num),
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, x: torch.Tensor, length: torch.Tensor | None = None, return_feature: bool = False):
        device = self.device
        max_audio_len = MAX_AUDIO_SAMPLES

        if length is not None:
            batch = [sample.detach().cpu().numpy() for sample in x]
            features = self.feature_extractor(
                batch,
                return_tensors="pt",
                sampling_rate=16_000,
                max_length=max_audio_len,
            )
        else:
            features = self.feature_extractor(
                x[0].detach().cpu(),
                return_tensors="pt",
                sampling_rate=16_000,
                max_length=max_audio_len,
            )

        input_features = features.input_features.to(device)

        if length is not None:
            length = self._get_feat_extract_output_lengths(length.detach().cpu())
        else:
            length = self._get_feat_extract_output_lengths(torch.tensor([len(x[0])]))

        self.backbone_model.encoder.embed_positions = (
            self.backbone_model.encoder.embed_positions.from_pretrained(self.embed_positions[:750])
        )

        hidden_states = self.backbone_model.encoder(
            input_features,
            output_hidden_states=True,
        ).hidden_states
        hidden_states = torch.stack(hidden_states, dim=0)[-1]

        hidden_states = hidden_states.transpose(1, 2)
        hidden_states = self.model_seq(hidden_states)
        hidden_states = hidden_states.transpose(1, 2)

        if length is not None and hidden_states.shape[0] > 1:
            pooled = []
            for sample_idx in range(hidden_states.shape[0]):
                actual_size = int(length[sample_idx])
                pooled.append(torch.mean(hidden_states[sample_idx, :actual_size, ...], dim=0))
            hidden_states = torch.stack(pooled)
        else:
            hidden_states = torch.mean(hidden_states, dim=1)

        predicted = self.out_layer(hidden_states)
        if return_feature:
            return predicted, hidden_states
        return predicted

    def _get_feat_extract_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        input_lengths = input_lengths // 160
        input_lengths = (input_lengths - 1) // 2 + 1
        return input_lengths


def _resolve_whisper_ids(pretrain_model: str) -> tuple[str, str, int]:
    mapping = {
        "whisper_tiny": ("openai/whisper-tiny", "openai/whisper-tiny", 750),
        "whisper_base": ("openai/whisper-tiny", "openai/whisper-base", 750),
        "whisper_small": ("openai/whisper-tiny", "openai/whisper-small", 750),
        "whisper_medium": ("openai/whisper-tiny", "openai/whisper-medium", 750),
        "whisper_large": ("openai/whisper-large-v3", "openai/whisper-large-v3", 750),
    }
    if pretrain_model not in mapping:
        raise ValueError(f"Unsupported Whisper backbone: {pretrain_model!r}")
    return mapping[pretrain_model]


def _get_feature_extractor(model_id: str) -> Any:
    if model_id in _WHISPER_FEATURE_EXTRACTORS:
        return _WHISPER_FEATURE_EXTRACTORS[model_id]

    with _WHISPER_FEATURE_LOCK:
        if model_id not in _WHISPER_FEATURE_EXTRACTORS:
            chunk_length = 15 if "large" in model_id else None
            kwargs: dict[str, Any] = {}
            if chunk_length is not None:
                kwargs["chunk_length"] = chunk_length
            _WHISPER_FEATURE_EXTRACTORS[model_id] = AutoFeatureExtractor.from_pretrained(
                model_id,
                **kwargs,
            )
        return _WHISPER_FEATURE_EXTRACTORS[model_id]


_shared_models: dict[str, WhisperWrapper] = {}
_shared_lock = threading.Lock()


class WhisperLoRaLID:
    def __init__(self, hf_model_id: str, registry_id: str, labels: list[str] | None = None) -> None:
        self.hf_model_id = hf_model_id
        self.model_id = registry_id
        self.labels = labels or INDIC_SPOKEN_LABELS
        self._model: WhisperWrapper | None = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _ensure_loaded(self) -> WhisperWrapper:
        if self._model is not None:
            return self._model

        cache_key = self.hf_model_id
        if cache_key in _shared_models:
            self._model = _shared_models[cache_key]
            return self._model

        with _shared_lock:
            if cache_key in _shared_models:
                self._model = _shared_models[cache_key]
                return self._model

            try:
                import loralib  # noqa: F401
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "loralib is required for Whisper LoRA LID models. "
                    "Install with: ~/venv/bin/pip install loralib"
                ) from exc

            log.info(
                "Loading Whisper LoRA LID model=%s (%s) device=%s",
                self.hf_model_id,
                self.model_id,
                self._device,
            )
            model = WhisperWrapper.from_pretrained(self.hf_model_id)
            model.to(self._device)
            model.eval()
            _shared_models[cache_key] = model
            self._model = model
            return model

    def warmup(self) -> None:
        silence = np.zeros(16_000, dtype=np.int16)
        self.detect(silence)

    def detect(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> LIDResult:
        if pcm_int16.size == 0:
            return LIDResult("", "unknown", 0.0)

        if sample_rate != 16_000:
            raise ValueError("Whisper LoRA LID expects 16 kHz audio")

        model = self._ensure_loaded()
        audio = pcm_int16_to_float32(pcm_int16)
        if audio.size > MAX_AUDIO_SAMPLES:
            audio = audio[:MAX_AUDIO_SAMPLES]

        waveform = torch.from_numpy(audio).float().unsqueeze(0).to(model.device)

        with torch.inference_mode():
            logits, _ = model(waveform, return_feature=True)
            probs = F.softmax(logits, dim=1)
            idx = int(probs.argmax(dim=1).item())
            confidence = float(probs[0, idx].item())

        label = self.labels[idx] if 0 <= idx < len(self.labels) else str(idx)
        code, name = parse_label_string(label)
        return LIDResult(language_code=code, language_name=name, confidence=confidence)
