import os
import json
import torch
import numpy as np
from transformers import BertJapaneseTokenizer, BertModel


MODEL_NAME = "cl-tohoku/bert-base-japanese-v3"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_PATH = os.path.join(BASE_DIR, "phase0_paragraph_chunks.json")
OUTPUT_PATH = os.path.join(BASE_DIR, "phase0_paragraph_embeddings.npy")


tokenizer = BertJapaneseTokenizer.from_pretrained(MODEL_NAME)
model = BertModel.from_pretrained(MODEL_NAME)
model.eval()


def mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


@torch.no_grad()
def embed_text(text: str):
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )
    outputs = model(**encoded)

    emb = mean_pooling(
        outputs.last_hidden_state,
        encoded["attention_mask"]
    )

    return emb.squeeze(0).cpu().numpy()


def main():

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    embeddings = []

    print(f"Embedding {len(chunks)} paragraph chunks...")

    for i, ch in enumerate(chunks):
        text = ch["text"]

        # optional small clean
        text = text.replace("\n", " ")

        emb = embed_text(text)
        embeddings.append(emb)

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(chunks)} done")

    embeddings = np.vstack(embeddings)

    np.save(OUTPUT_PATH, embeddings)

    print("Embedding finished!")
    print("Saved to:", OUTPUT_PATH)
    print("Shape:", embeddings.shape)


if __name__ == "__main__":
    main()
