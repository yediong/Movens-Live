import torch
from transformers.cache_utils import DynamicCache


class ExactHFVoiceGraphs:
    @torch.inference_mode()
    def __init__(self, voice, prefix, max_tokens=48):
        self.voice = voice
        self.prefix = prefix
        self.graphs, self.inputs, self.outputs, self.owners = ([], [], [], [])
        self.initial = DynamicCache(
            ddp_cache_data=[(x.keys.clone(), x.values.clone()) for x in prefix["past"].layers]
        )
        self.offset = prefix["mask"].shape[1]
        self.index = 0
        device = next(voice.parameters()).device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        past = self.initial
        with torch.cuda.stream(stream):
            for i in range(max_tokens):
                kv = [(x.keys, x.values) for x in past.layers]
                emb = torch.zeros(
                    (1, 1, voice.model.config.hidden_size), device=device, dtype=torch.bfloat16
                )
                pos = torch.full((3, 1, 1), self.offset + i, device=device, dtype=torch.long)
                cp = torch.tensor([self.offset + i], device=device)

                def forward(kv=kv, emb=emb, pos=pos, cp=cp):
                    side = DynamicCache(ddp_cache_data=kv)
                    return voice.model(
                        inputs_embeds=emb,
                        attention_mask=None,
                        position_ids=pos,
                        cache_position=cp,
                        past_key_values=side,
                        use_cache=True,
                        return_dict=True,
                    )

                forward()
                forward()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = forward()
                self.graphs.append(graph)
                self.inputs.append(emb)
                self.outputs.append(out)
                self.owners.append((kv, pos, cp))
                past = out.past_key_values
        torch.cuda.current_stream(device).wait_stream(stream)
        stream.synchronize()

    @torch.inference_mode()
    def reset_from(self, prefix):
        if len(prefix.layers) != len(self.initial.layers) or prefix.get_seq_length() != self.offset:
            raise ValueError("Voice prefix shape changed")
        for dst, src in zip(self.initial.layers, prefix.layers):
            dst.keys.copy_(src.keys)
            dst.values.copy_(src.values)
        self.index = 0

    @torch.inference_mode()
    def step(self, voice, embeddings, position_ids):
        if voice is not self.voice or self.index >= len(self.graphs):
            raise ValueError("Invalid voice graph owner or token count")
        i = self.index
        if embeddings.shape != self.inputs[i].shape or embeddings.dtype != self.inputs[i].dtype:
            raise ValueError("Voice graph input shape or dtype changed")
        self.inputs[i].copy_(embeddings)
        self.graphs[i].replay()
        self.index += 1
        return self.outputs[i].last_hidden_state.clone()
