"""CPU-only inference for the pinned BGE-small Chinese BERT in the Windows kit."""

import json

import numpy as np


class PortableBGE:
    def __init__(self, folder):
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=512)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf8"))
        self.weights = load_file(str(folder / "model.safetensors"))

    def linear(self, x, name):
        return x @ self.weights[name + ".weight"].T + self.weights[name + ".bias"]

    def norm(self, x, name):
        centered = x - x.mean(axis=-1, keepdims=True)
        scaled = centered / np.sqrt(
            (centered**2).mean(axis=-1, keepdims=True) + self.config["layer_norm_eps"]
        )
        return scaled * self.weights[name + ".weight"] + self.weights[name + ".bias"]

    def forward(self, ids):
        w = self.weights
        n = len(ids)
        x = (
            w["embeddings.word_embeddings.weight"][ids]
            + w["embeddings.token_type_embeddings.weight"][0]
        )
        x = self.norm(x + w["embeddings.position_embeddings.weight"][:n], "embeddings.LayerNorm")
        heads = self.config["num_attention_heads"]
        for i in range(self.config["num_hidden_layers"]):
            base = f"encoder.layer.{i}."
            q, k, v = [
                self.linear(x, base + "attention.self." + key)
                .reshape(n, heads, -1)
                .transpose(1, 0, 2)
                for key in ("query", "key", "value")
            ]
            logits = (q @ k.swapaxes(-1, -2)) / (q.shape[-1] ** 0.5)
            probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            context = (probs @ v).transpose(1, 0, 2).reshape(n, -1)
            x = self.norm(
                x + self.linear(context, base + "attention.output.dense"),
                base + "attention.output.LayerNorm",
            )
            z = self.linear(x, base + "intermediate.dense")
            # GELU with a vectorized approximation of erf (Abramowitz and Stegun 7.1.26).
            a = np.abs(z) * 0.7071067811865476
            t = 1 / (1 + 0.3275911 * a)
            polynomial = (
                ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
                + 0.254829592
            ) * t
            z = 0.5 * z * (1 + np.sign(z) * (1 - polynomial * np.exp(-a * a)))
            x = self.norm(x + self.linear(z, base + "output.dense"), base + "output.LayerNorm")
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    def encode(self, texts, prefix):
        from .dense import Embedding

        result = []
        for text in texts:
            enc = self.tokenizer.encode(prefix + text)
            vectors = self.forward(enc.ids)
            keep = [
                a >= len(prefix) and not special
                for (a, _), special in zip(enc.offsets, enc.special_tokens_mask)
            ]
            result.append(Embedding(vectors[0].copy(), vectors[keep]))
        return result
