from __future__ import annotations

import torch
import torch.nn as nn


N_LABELS = 18
IMAGE_DIM = 768
BERT_DIM = 768
CLIP_DIM = 768
LLM_DIM = 54


DEFAULT_CONFIG = {
    "image_adapter": {"dropout": 0.3, "latent_dim": 512},
    "bert_adapter": {"dropout": 0.3, "latent_dim": 512},
    "clip_adapter": {"dropout": 0.3, "latent_dim": 512},
    "image_vae_adapter": {"dropout": 0.4, "latent_dim": 256},
    "bert_vae_adapter": {"dropout": 0.4, "latent_dim": 256},
    "clip_vae_adapter": {"dropout": 0.4, "latent_dim": 256},
    "llm_eps": 0.02,
    "image_head": {
        "dropout": 0.5,
        "hidden_dim": [1280],
        "bilinear_image_bert": {"dim": 384, "rank": 1},
        "bilinear_image_clip": {"dim": 384, "rank": 1},
    },
    "text_head": {
        "dropout": 0.5,
        "hidden_dim": [1280],
        "bilinear_bert_clip": {"dim": 384, "rank": 1},
        "bilinear_bert_image": {"dim": 384, "rank": 1},
        "bilinear_clip_image": {"dim": 384, "rank": 1},
        "bilinear_bert_llm": {"dim": 384, "rank": 1},
        "bilinear_clip_llm": {"dim": 384, "rank": 1},
        "bilinear_image_llm": {"dim": 384, "rank": 1},
    },
    "fused_head": {
        "dropout": 0.45,
        "hidden_dim": [1536],
        "bilinear_image_bert": {"dim": 384, "rank": 1},
        "bilinear_image_clip": {"dim": 384, "rank": 1},
        "bilinear_bert_clip": {"dim": 384, "rank": 1},
        "bilinear_image_llm": {"dim": 384, "rank": 1},
        "bilinear_bert_llm": {"dim": 384, "rank": 1},
        "bilinear_clip_llm": {"dim": 384, "rank": 1},
    },
}


class Adapter(nn.Module):
    def __init__(self, in_dim: int, config: dict, activate: bool):
        super().__init__()
        out_dim = config["latent_dim"]
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU() if activate else nn.Identity(),
            nn.LayerNorm(out_dim),
            nn.Dropout(config["dropout"]),
        )

    def forward(self, x):
        return self.net(x)


class LowRankBilinear(nn.Module):
    def __init__(self, x_dim: int, y_dim: int, out_dim: int, rank: int):
        super().__init__()
        self.x_proj = nn.ModuleList([nn.Linear(x_dim, out_dim, bias=False) for _ in range(rank)])
        self.y_proj = nn.ModuleList([nn.Linear(y_dim, out_dim, bias=False) for _ in range(rank)])

    def forward(self, x, y):
        return sum(x_proj(x) * y_proj(y) for x_proj, y_proj in zip(self.x_proj, self.y_proj))


class PairBilinears(nn.Module):
    def __init__(self, pairs: list[tuple[str, str, str, int, int]], config: dict):
        super().__init__()
        self.pairs = [(name, left, right) for name, left, right, _, _ in pairs]
        self.layers = nn.ModuleDict(
            {
                name: LowRankBilinear(left_dim, right_dim, config[name]["dim"], config[name]["rank"])
                for name, _, _, left_dim, right_dim in pairs
            }
        )
        self.out_dim = sum(config[name]["dim"] for name, _, _ in self.pairs)

    def forward(self, values: dict[str, torch.Tensor]):
        return torch.cat([self.layers[name](values[left], values[right]) for name, left, right in self.pairs], dim=-1)


class LLMLogits(nn.Module):
    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return torch.log((x + self.eps) / (1.0 + self.eps - x))


class Head(nn.Module):
    def __init__(self, in_dim: int, config: dict):
        super().__init__()
        dims = [in_dim, *config["hidden_dim"]]
        layers = []
        for src, dst in zip(dims[:-1], dims[1:]):
            layers += [nn.LayerNorm(src), nn.Linear(src, dst), nn.GELU(), nn.Dropout(config["dropout"])]
        layers.append(nn.Linear(dims[-1], N_LABELS))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MultimodalClassifier(nn.Module):
    def __init__(self, config: dict | None = None):
        super().__init__()
        self.config = config or DEFAULT_CONFIG
        c = self.config
        img = c["image_adapter"]["latent_dim"]
        bert = c["bert_adapter"]["latent_dim"]
        clip = c["clip_adapter"]["latent_dim"]
        img_vae = c["image_vae_adapter"]["latent_dim"]
        bert_vae = c["bert_vae_adapter"]["latent_dim"]
        clip_vae = c["clip_vae_adapter"]["latent_dim"]

        self.image_adapter = Adapter(IMAGE_DIM, c["image_adapter"], True)
        self.bert_adapter = Adapter(BERT_DIM, c["bert_adapter"], True)
        self.clip_adapter = Adapter(CLIP_DIM, c["clip_adapter"], True)
        self.image_vae_adapter = Adapter(IMAGE_DIM, c["image_vae_adapter"], False)
        self.bert_vae_adapter = Adapter(BERT_DIM, c["bert_vae_adapter"], False)
        self.clip_vae_adapter = Adapter(CLIP_DIM, c["clip_vae_adapter"], False)
        self.llm_logits = LLMLogits(c["llm_eps"])

        image_pairs = [
            ("bilinear_image_bert", "image", "bert", img, bert_vae),
            ("bilinear_image_clip", "image", "clip", img, clip_vae),
        ]
        text_pairs = [
            ("bilinear_bert_clip", "bert", "clip", bert, clip),
            ("bilinear_bert_image", "bert", "image", bert, img_vae),
            ("bilinear_clip_image", "clip", "image", clip, img_vae),
            ("bilinear_bert_llm", "bert", "llm", bert, LLM_DIM),
            ("bilinear_clip_llm", "clip", "llm", clip, LLM_DIM),
            ("bilinear_image_llm", "image", "llm", img_vae, LLM_DIM),
        ]
        fused_pairs = [
            ("bilinear_image_bert", "image", "bert", img, bert),
            ("bilinear_image_clip", "image", "clip", img, clip),
            ("bilinear_bert_clip", "bert", "clip", bert, clip),
            ("bilinear_image_llm", "image", "llm", img, LLM_DIM),
            ("bilinear_bert_llm", "bert", "llm", bert, LLM_DIM),
            ("bilinear_clip_llm", "clip", "llm", clip, LLM_DIM),
        ]
        self.image_bilinear = PairBilinears(image_pairs, c["image_head"])
        self.text_bilinear = PairBilinears(text_pairs, c["text_head"])
        self.fused_bilinear = PairBilinears(fused_pairs, c["fused_head"])

        self.image_classifier = Head(img + bert_vae + clip_vae + self.image_bilinear.out_dim, c["image_head"])
        self.text_classifier = Head(bert + clip + img_vae + LLM_DIM + self.text_bilinear.out_dim, c["text_head"])
        self.fused_classifier = Head(img + bert + clip + LLM_DIM + self.fused_bilinear.out_dim, c["fused_head"])

    def forward(self, image, bert, clip, image_vae, vae_bert, vae_clip, llm_score):
        image = self.image_adapter(image)
        bert = self.bert_adapter(bert)
        clip = self.clip_adapter(clip)
        image_vae = self.image_vae_adapter(image_vae)
        vae_bert = self.bert_vae_adapter(vae_bert)
        vae_clip = self.clip_vae_adapter(vae_clip)
        llm = self.llm_logits(llm_score)

        image_values = {"image": image, "bert": vae_bert, "clip": vae_clip}
        text_values = {"bert": bert, "clip": clip, "image": image_vae, "llm": llm}
        fused_values = {"image": image, "bert": bert, "clip": clip, "llm": llm}

        image_logits = self.image_classifier(torch.cat([image, vae_bert, vae_clip, self.image_bilinear(image_values)], dim=-1))
        text_logits = self.text_classifier(torch.cat([bert, clip, image_vae, llm, self.text_bilinear(text_values)], dim=-1))
        fused_logits = self.fused_classifier(torch.cat([image, bert, clip, llm, self.fused_bilinear(fused_values)], dim=-1))
        return image_logits, text_logits, fused_logits
