import os
import json
import numpy as np
import faiss
import torch
from transformers import BertJapaneseTokenizer, BertModel
from phase0_story_bible_extractor import extract_story_bible_phase0


# ===== 設定 =====
MODEL_NAME = "cl-tohoku/bert-base-japanese-v3"
INDEX_DIR = "data/index"
TOP_K = 5

# ===== モデル読み込み =====
tokenizer = BertJapaneseTokenizer.from_pretrained(MODEL_NAME)
model = BertModel.from_pretrained(MODEL_NAME)
model.eval()


def mean_pooling(last_hidden_state, attention_mask):
    """
    トークン表現の平均プーリング
    """
    mask = attention_mask.unsqueeze(-1).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return (summed / counts).squeeze(0)


@torch.no_grad()
def embed_query(text):
    """
    クエリ文を embedding に変換
    """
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
    vec = emb.cpu().numpy().astype("float32").reshape(1, -1)
    faiss.normalize_L2(vec)
    return vec


def load_meta(meta_path):
    """
    chunk のメタ情報を読み込む
    """
    meta = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line))
    return meta


def retrieve(base_name, query, top_k=TOP_K):
    """
    クエリに対して関連 chunk を取得
    """
    index_path = os.path.join(INDEX_DIR, f"{base_name}.faiss")
    meta_path = os.path.join(INDEX_DIR, f"{base_name}_meta.jsonl")

    index = faiss.read_index(index_path)
    meta = load_meta(meta_path)

    q_vec = embed_query(query)
    scores, indices = index.search(q_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "score": float(score),
            "chunk_id": meta[idx]["chunk_id"],
            "para_range": meta[idx].get("para_range"),
            "sent_range": meta[idx].get("sent_range"),
            "text": meta[idx]["text"]
        })

    return results


if __name__ == "__main__":
    base_name = input("作品ID（例: N1568K）: ").strip()
    query = input("クエリ: ").strip()

    results = retrieve(base_name, query)

    for i, r in enumerate(results, 1):
        print("=" * 60)
        print(f"[{i}] score={r['score']:.4f}  id={r['chunk_id']}")
        print(f"para={r['para_range']} sent={r['sent_range']}")
        print(r["text"][:400])
    do_extract = input("\nPhase0 Story Bible を生成しますか？ (y/n): ").strip().lower()

    if do_extract == "y":
        bible = extract_story_bible_phase0(results)

        import os, json
        os.makedirs("data/phase0", exist_ok=True)
        out_path = os.path.join("data/phase0", f"{base_name}_story_bible_phase0.json")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(bible, f, ensure_ascii=False, indent=2)

        print("\nSaved:", out_path)
