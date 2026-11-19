"""Capture only the query row of eval self-attention while retaining SDPA."""
from contextlib import contextmanager
import math
import torch
import torch.nn.functional as F


@contextmanager
def capture_query_attention(model):
    if model.training:
        raise ValueError('Query attention diagnostics require evaluation mode')
    layers = list(model.encoder.layers)
    weights = [None]*len(layers)
    handles = []
    class Capture:
        def stacked(self):
            if any(w is None for w in weights):
                raise RuntimeError('Missing encoder attention')
            return torch.stack(weights)
    def hook(index):
        def capture(module, args, kwargs):
            query, key, value = args[:3]
            if not module.batch_first or not module._qkv_same_embed_dim or module.bias_k is not None or module.add_zero_attn:
                raise ValueError('Unsupported attention configuration')
            if query is not key or key is not value or kwargs.get('attn_mask') is not None:
                raise ValueError('Expected unmasked self-attention with a key padding mask')
            width = module.embed_dim; heads = module.num_heads; d = width//heads
            bias = module.in_proj_bias
            q = F.linear(query[:, -1:], module.in_proj_weight[:width], None if bias is None else bias[:width])
            k = F.linear(key, module.in_proj_weight[width:2*width], None if bias is None else bias[width:2*width])
            q = q.reshape(len(q), 1, heads, d).transpose(1, 2)
            k = k.reshape(len(k), k.shape[1], heads, d).transpose(1, 2)
            logits = (q / math.sqrt(d)) @ k.transpose(-2, -1)
            padding = kwargs.get('key_padding_mask')
            if padding is not None:
                if padding.dtype == torch.bool:
                    logits = logits.masked_fill(padding[:, None, None, :], -torch.inf)
                else:
                    logits = logits + padding[:, None, None, :]
            weights[index] = logits.softmax(-1)[:, :, 0].detach()
        return capture
    try:
        for index, layer in enumerate(layers):
            handles.append(layer.self_attn.register_forward_pre_hook(hook(index), with_kwargs=True))
        yield Capture()
    finally:
        for handle in handles: handle.remove()
