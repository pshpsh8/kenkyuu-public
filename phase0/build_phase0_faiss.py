import os
import json
import numpy as np
import faiss


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

EMB_PATH   = os.path.join(BASE_DIR, "phase0_paragraph_embeddings.npy")
CHUNK_PATH = os.path.join(BASE_DIR, "phase0_paragraph_chunks.json")

INDEX_DIR  = os.path.join(BASE_DIR, "faiss_index")
os.makedirs(INDEX_DIR, exist_ok=True)

INDEX_PATH = os.path.join(INDEX_DIR, "phase0_faiss.index")
META_PATH  = os.path.join(INDEX_DIR, "phase0_faiss_meta.json")


def main():

    embeddings = np.load(EMB_PATH).astype("float32")

    with open(CHUNK_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    assert len(chunks) == embeddings.shape[0]

    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)

    meta = [{
        "chunk_id": ch["chunk_id"],
        "chapter": ch["chapter"],
        "section": ch["section"],
        "text": ch["text"]
    } for ch in chunks]

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"FAISS build finished. Vectors: {embeddings.shape[0]}, Dim: {dim}")


if __name__ == "__main__":
    main()
