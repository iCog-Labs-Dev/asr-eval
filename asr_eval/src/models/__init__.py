"""Model registry and adapter factory for Phase A baselines."""

from typing import Any

from models.base import BaseASRAdapter
from models.buzzasr import BuzzASRAdapter
from models.ethio_asr import EthioASRAdapter
from models.mms import MMSAdapter
from models.sunbird_whisper import SunbirdWhisperAdapter

VALID_GROUPS = {"general", "supervised_waxal"}

# Maps alias and Hugging Face ID -> (AdapterClass, default_kwargs, group)
MODEL_REGISTRY: dict[str, tuple[type[BaseASRAdapter], dict[str, Any], str]] = {
    "ethio-asr": (
        EthioASRAdapter,
        {"model_id": "badrex/Ethio-ASR-oromo"},
        "supervised_waxal",
    ),
    "badrex/Ethio-ASR-oromo": (
        EthioASRAdapter,
        {"model_id": "badrex/Ethio-ASR-oromo"},
        "supervised_waxal",
    ),
    "mms": (
        MMSAdapter,
        {"model_id": "facebook/mms-1b-all", "target_lang": "orm"},
        "general",
    ),
    "facebook/mms-1b-all": (
        MMSAdapter,
        {"model_id": "facebook/mms-1b-all", "target_lang": "orm"},
        "general",
    ),
    "buzzasr": (
        BuzzASRAdapter,
        {"model_id": "BuzzASR/oromo"},
        "general",
    ),
    "BuzzASR/oromo": (
        BuzzASRAdapter,
        {"model_id": "BuzzASR/oromo"},
        "general",
    ),
    "sunbird-whisper": (
        SunbirdWhisperAdapter,
        {"model_id": "Sunbird/asr-whisper-51-african-languages", "lang_code": "orm"},
        "supervised_waxal",
    ),
    "Sunbird/asr-whisper-51-african-languages": (
        SunbirdWhisperAdapter,
        {"model_id": "Sunbird/asr-whisper-51-african-languages", "lang_code": "orm"},
        "supervised_waxal",
    ),
}


def build_adapter(name: str, device: str) -> BaseASRAdapter:
    """Instantiate an ASR adapter from MODEL_REGISTRY."""
    entry = MODEL_REGISTRY.get(name)
    if entry is None:
        raise ValueError(f"Unknown model {name!r}. Choose from: {sorted(MODEL_REGISTRY)}")
    adapter_cls, default_kwargs, _group = entry
    # pyrefly: ignore[unexpected-keyword]
    return adapter_cls(device=device, **default_kwargs)
