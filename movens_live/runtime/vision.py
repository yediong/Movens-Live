import numpy as np
import torch
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def geometry(net, t, batch=1):
    grid = torch.tensor([[t, 16, 16]] * batch, dtype=torch.long)
    rotary = net.rot_pos_emb(grid)
    index, cu = net.get_window_index(grid)
    index = index.to("cuda")
    cu_window = torch.unique_consecutive(torch.tensor(cu, dtype=torch.int32, device="cuda"))
    cu_full = torch.nn.functional.pad(
        torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0]).cumsum(0, dtype=torch.int32),
        (1, 0),
    ).to("cuda")
    seq = batch * t * 256
    unit = net.spatial_merge_unit
    rotary = rotary.reshape(seq // unit, unit, -1)[index, :, :].reshape(seq, -1)
    return dict(
        index=index,
        reverse=torch.argsort(index),
        rotary=rotary,
        full=cu_full,
        window=cu_window,
        max_full=int((cu_full[1:] - cu_full[:-1]).max()),
        max_window=int((cu_window[1:] - cu_window[:-1]).max()),
    )


def attention(attn, x, cu, rot, max_length):
    length = x.shape[0]
    q = attn.q(x).reshape(length, attn.num_heads, -1)
    k = attn.k(x).reshape(length, attn.num_heads, -1)
    v = attn.v(x).reshape(length, attn.num_heads, -1)
    q = m.apply_rotary_pos_emb_vision(q.unsqueeze(0), rot).squeeze(0)
    k = m.apply_rotary_pos_emb_vision(k.unsqueeze(0), rot).squeeze(0)
    q = q.transpose(0, 1).unsqueeze(0)
    k = k.transpose(0, 1).unsqueeze(0)
    v = v.transpose(0, 1).unsqueeze(0)
    y, _ = ALL_ATTENTION_FUNCTIONS["flash_attention_2"](
        attn,
        q,
        k,
        v,
        attention_mask=None,
        scaling=attn.scaling,
        dropout=0.0,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=max_length,
        max_length_k=max_length,
        is_causal=False,
    )
    return attn.proj(y.reshape(length, -1).contiguous())


def core(net, px, g):
    x = net.patch_embed(px)
    length = x.shape[0]
    unit = net.spatial_merge_unit
    x = x.reshape(length // unit, unit, -1)[g["index"], :, :].reshape(length, -1)
    for i, block in enumerate(net.blocks):
        full = i in net.fullatt_block_indexes
        cu = g["full"] if full else g["window"]
        maximum = g["max_full"] if full else g["max_window"]
        x = x + attention(block.attn, block.norm1(x), cu, g["rotary"], maximum)
        x = x + block.mlp(block.norm2(x))
    return net.merger(x)[g["reverse"], :]


def pixels_batch(processor, frames, batch_size):
    import torch

    clips = [torch.from_numpy(np.asarray(x)).permute(0, 3, 1, 2) for x in frames]
    clips.extend([clips[-1]] * (batch_size - len(clips)))
    inputs = processor(
        videos=clips,
        do_sample_frames=False,
        size={"shortest_edge": 224**2, "longest_edge": 224**2},
        return_tensors="pt",
    )
    pixels = inputs["pixel_values_videos"].to(dtype=torch.bfloat16)
    return pixels.pin_memory() if torch.cuda.is_available() else pixels


class PairEncoder:
    def __init__(self, front, processor, batch_size, example):
        import torch

        self.batch_size = batch_size
        self.processor = processor
        self.net = front.visual
        self.geo = geometry(self.net, 1, batch=batch_size)
        px = pixels_batch(processor, example, batch_size)
        self.buffer = px.to("cuda", non_blocking=True)
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm), torch.inference_mode():
            for _ in range(2):
                core(self.net, self.buffer, self.geo)
        warm.synchronize()
        torch.cuda.current_stream().wait_stream(warm)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.inference_mode():
            self.output = core(self.net, self.buffer, self.geo)
        torch.cuda.synchronize()

    def encode(self, px, count):
        import torch

        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            self.buffer.copy_(px, non_blocking=True)
            self.graph.replay()
            return self.output.view(self.batch_size, 64, 2048)[:count].cpu().contiguous()
