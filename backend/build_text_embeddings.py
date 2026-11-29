from __future__ import annotations

import json

import torch
from ultralytics.nn.text_model import build_text_model

from main import DEER_ONLY_PROMPTS, DETECTION_CLASSES, TEXT_EMBEDDINGS_PATH


def build_text_embeddings() -> None:
    prompts = tuple(dict.fromkeys((*DETECTION_CLASSES, *DEER_ONLY_PROMPTS)))
    text_model = build_text_model("clip:ViT-B/32", device=torch.device("cpu"))
    with torch.inference_mode():
        tokens = text_model.tokenize(list(prompts))
        features = text_model.encode_text(tokens).detach().cpu()

    with TEXT_EMBEDDINGS_PATH.open("w", encoding="utf-8") as embeddings_file:
        json.dump(
            {prompt: features[index].tolist() for index, prompt in enumerate(prompts)},
            embeddings_file,
        )
    print(f"Saved text embeddings for {len(prompts)} prompts.")


if __name__ == "__main__":
    build_text_embeddings()
