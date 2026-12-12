from time import perf_counter

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from src.cache.storage import append


class PrefixReplayCache(DynamicCache):
    """Transformers 4.55 Qwen cache for global attention; request-private tail."""
    def __init__(self, codec):
        super().__init__()
        self.codec = codec
        self.tail = [(None, None) for _ in codec.payload]
        self.parent = None
        self.reconstruct_host_s = 0.0

    def get_seq_length(self, layer_idx=0, cache_position=None):
        key, _ = self.tail[layer_idx]
        return self.codec.length + (0 if key is None else key.shape[-2])

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.get_seq_length(layer_idx) + cache_position.numel(), 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        started = perf_counter()
        prefix = self.codec.decode(layer_idx, self.parent)
        if self.codec.method == "adjacent":
            self.parent = prefix if layer_idx < len(self.tail) - 1 else None
        current = tuple(append(old, x) for old, x in zip(self.tail[layer_idx], (key_states, value_states)))
        self.tail[layer_idx] = current
        result = tuple(append(x, y) for x, y in zip(prefix, current))
        self.reconstruct_host_s += perf_counter() - started
        return result

    def bytes(self):
        return self.codec.bytes(self.tail)


def load_model(path, dtype, device, backend):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, torch_dtype=dtype, attn_implementation=backend,
    ).eval().to(device)
    if model.config.model_type != "qwen2" or getattr(model.config, "use_sliding_window", False):
        raise ValueError("The compressed prefix cache currently supports Qwen2 global attention")
    return model, tokenizer


def cache_pairs(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]
