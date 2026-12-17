"""Initialize released components from config, without downloading base weights."""
from accelerate import init_empty_weights
import torch


def load_diffusers_component(cls, directory, dtype):
    config = cls.load_config(str(directory))
    with init_empty_weights():
        model = cls.from_config(config)
    return model.to(dtype=dtype)


def load_qwen_text_component(cls, directory, dtype):
    from transformers import Qwen2_5_VLConfig
    config = Qwen2_5_VLConfig.from_pretrained(str(directory), local_files_only=True)
    with init_empty_weights():
        model = cls(config)
    return model.to(dtype=dtype)
