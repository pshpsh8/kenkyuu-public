import json
from pathlib import Path

# ============================
# パス設定（データ層と処理層を分離）
# ============================

# プロジェクトルート（研究計画フォルダ）
BASE_DIR = Path(__file__).resolve().parent.parent

# 原文JSON（小説データ）
NOVEL_PATH = BASE_DIR / "N1842LM" / "novel_full.json"

# Phase0用chunk出力先
OUTPUT_PATH = Path(__file__).resolve().parent / "phase0_chunks.json"


# ============================
# メイン処理
# ============================

def main():
    print("原文データを読み込み中：", NOVEL_PATH)

    with open(NOVEL_PATH, "r", encoding="utf-8") as f:
        novel = json.load(f)

    results = []
    cid = 1

    # ----------------------------
    # 第一章のみを使用
    # ----------------------------

    first_chapter = novel[0]   # 最初の章（第1章）

    chapter_title = first_chapter["chapter_title"]
    print("使用する章：", chapter_title)

    for ep in first_chapter["episodes"]:
        text = ep["text"].strip()

        # 空テキストは除外
        if not text:
            continue

        results.append({
            "chunk_id": f"chunk_{cid:05d}",
            "chapter": chapter_title,
            "title": ep["title"],
            "text": text
        })

        cid += 1

    print("生成されたchunk数：", len(results))

    # ----------------------------
    # JSONとして保存
    # ----------------------------

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("Phase0用chunkを保存しました：", OUTPUT_PATH)


if __name__ == "__main__":
    main()
