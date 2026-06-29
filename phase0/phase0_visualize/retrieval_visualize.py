import json
import numpy as np
import faiss
import torch
import os
from transformers import BertJapaneseTokenizer, BertModel


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(BASE_DIR)   

CHUNKS_PATH = os.path.join(BASE_DIR, "phase0_paragraph_chunks.json")
EMB_PATH = os.path.join(BASE_DIR, "phase0_paragraph_embeddings.npy")
FAISS_PATH = os.path.join(BASE_DIR, "faiss_index", "phase0_faiss.index")

MODEL_NAME = "cl-tohoku/bert-base-japanese-v3"


tokenizer = BertJapaneseTokenizer.from_pretrained(MODEL_NAME)
model = BertModel.from_pretrained(MODEL_NAME)
model.eval()


def mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


@torch.no_grad()
def embed_query(text: str):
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

    return emb.squeeze(0).cpu().numpy().astype("float32")



def main():

    print("Loading chunks...")
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print("Loading embeddings...")
    embeddings = np.load(EMB_PATH).astype("float32")

    print("Loading FAISS index...")
    index = faiss.read_index(FAISS_PATH)

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    print("\n==== Retrieval Visualization ====\n")

    while True:
        query = input("query")

        if query.lower() == "exit":
            break

        q_emb = embed_query(query).reshape(1, -1)

        K = 5
        distances, indices = index.search(q_emb, K)

        print("\n--- Top Retrieval Results ---\n")

        for rank in range(K):
            idx = indices[0][rank]
            score = distances[0][rank]

            chunk = chunks[idx]

            print(f"Rank {rank+1}")
            print("Score:", round(float(score), 4))
            print("Chunk ID:", chunk.get("chunk_id", "N/A"))
            print("Text:")
            print(chunk["text"])
            print("-" * 60)

        print("\n===============================\n")


if __name__ == "__main__":
    main()
