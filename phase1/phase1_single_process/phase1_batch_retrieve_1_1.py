import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
import torch
from transformers import BertJapaneseTokenizer, BertModel


# =========================================================
# パス設定 / 路径设置
# =========================================================
ROOT = Path(__file__).resolve().parents[2]

PHASE0_DIR = ROOT / "phase0"
PHASE1_DIR = ROOT / "phase1"

# 新版 item 文件
# / 新版 item 文件路径
ITEMS_PATH = PHASE1_DIR / "phase1_item" / "outputs_items" / "phase1_items.json"

# FAISS index
# / FAISS 索引路径
FAISS_INDEX_PATH = PHASE0_DIR / "faiss_index" / "phase0_faiss.index"
FAISS_META_PATH = PHASE0_DIR / "faiss_index" / "phase0_faiss_meta.json"

# 输出目录
# / 输出目录
OUT_DIR = PHASE1_DIR / "phase1_single_process" / "outputs_retrieve"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = OUT_DIR / "phase1_retrieve_manifest.json"


# =========================================================
# モデル設定 / 模型设置
# =========================================================
MODEL_NAME = "cl-tohoku/bert-base-japanese-v3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOPK = 8
CANDIDATE_POOL = 24


# =========================================================
# tokenizer / model
# =========================================================
tokenizer = BertJapaneseTokenizer.from_pretrained(MODEL_NAME)
model = BertModel.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()


# =========================================================
# 基本関数 / 基础函数
# =========================================================
def load_json(path: Path) -> Any:
    """JSON を読み込む / 读取 JSON"""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj: Any) -> None:
    """JSON を保存する / 保存 JSON"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_phase1_items(path: Path) -> List[Dict[str, Any]]:
    """
    新版 phase1_items.json を読み込む
    / 读取新版 phase1_items.json

    期待形式:
    [
      {...item...},
      {...item...}
    ]
    """
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list at {path}, but got {type(data)}")
    return data


def load_meta(path: Path) -> List[Dict[str, Any]]:
    """FAISS metadata を読み込む / 读取 FAISS metadata"""
    meta = load_json(path)
    if not isinstance(meta, list):
        raise ValueError("FAISS meta must be a list")
    return meta


def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """平均プーリング / 平均池化"""
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


@torch.no_grad()
def embed_query(text: str) -> np.ndarray:
    """テキストを埋め込みベクトルへ変換 / 将文本转换为向量"""
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    ).to(DEVICE)

    outputs = model(**encoded)
    pooled = mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
    vec = pooled[0].detach().cpu().numpy().astype("float32")

    # 正規化 / 归一化
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def unique_keep_order(seq: List[str]) -> List[str]:
    """順序を保って重複削除 / 保持顺序去重"""
    seen = set()
    out = []
    for x in seq:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def is_noise_text(text: str) -> bool:
    """
    ノイズっぽいテキストを判定
    / 判断文本是否像噪声
    """
    if not text:
        return True

    stripped = text.strip()
    if not stripped:
        return True

    # 記号ばかり / 几乎全是符号
    no_symbols = re.sub(r"[\s\W_]+", "", stripped)
    if len(no_symbols) == 0:
        return True

    return False


# =========================================================
# verification_focus ヒント / verification_focus 提示词
# =========================================================
FOCUS_HINTS_BY_TYPE_AND_FOCUS = {
    ("character", "verify_identity"): ["正体", "身分", "誰", "人物"],
    ("character", "verify_role"): ["役割", "肩書", "立場"],
    ("character", "verify_state"): ["状態", "損傷", "負傷", "異常"],
    ("character", "verify_state_change"): ["変化", "覚醒", "回復", "硬直"],
    ("character", "verify_action"): ["行動", "戦闘", "使用", "支援"],

    ("organization", "verify_role"): ["役割", "任務", "権限", "所属"],
    ("organization", "verify_state"): ["状態", "編制", "装備", "仕様"],
    ("organization", "verify_action"): ["行動", "追撃", "索敵", "制圧"],

    ("term", "verify_term_definition"): ["定義", "意味", "とは", "何"],
    ("term", "verify_term_function"): ["機能", "用途", "働き", "役割"],
    ("term", "verify_term_constraint"): ["制約", "条件", "制限", "不可"],

    ("relation", "verify_relation"): ["関係", "対立", "協力", "支配"],

    ("event", "verify_event_occurrence"): ["発生", "出来事", "起きる", "明かす"],

    ("unresolved", "verify_unresolved_status"): ["未解明", "不明", "謎", "未解決"],

    ("world_constraint", "verify_world_rule"): ["規則", "ルール", "法則"],
    ("world_constraint", "verify_world_condition"): ["条件", "場合", "とき"],
    ("world_constraint", "verify_world_mechanism"): ["仕組み", "埋め込む", "組み込む", "作動"],
}


# =========================================================
# event 専用 query 強化
# =========================================================
EVENT_QUERY_HINTS = {
    "現れる": [
        "現れる", "現れた", "現れて", "現れ",
        "姿を見せる", "姿を現す", "姿を現した",
        "出てくる", "出てきた", "出現", "踏み出す", "現れ出る"
    ],
    "明かす": [
        "明かす", "明かした", "明かして",
        "告げる", "告げた", "告げて",
        "語る", "語った", "語って",
        "口にする", "口にした", "打ち明ける", "打ち明けた"
    ],
    "体当たりをする": [
        "体当たり", "体当たりする", "体当たりした",
        "ぶつかる", "ぶつかった", "突進", "突っ込む", "突っ込んだ",
        "身を投げ出す", "身を投げ出した",
        "前に立つ", "前に立った", "庇う", "庇った", "守る", "守った"
    ],
    "守る": [
        "守る", "守った", "守って",
        "庇う", "庇った",
        "身を挺する", "身を挺した",
        "前に立つ", "前に立った"
    ],
    "起動する": [
        "起動", "起動する", "起動した", "起動しよう",
    ],
    "停止する": [
        "停止", "停止する", "停止した", "止まる", "止まった",
    ],
    "再起動する": [
        "再起動", "再起動する", "再起動した",
    ],
}


# =========================================================
# 重要語の簡易抽出 / 关键字简单抽取
# =========================================================
def split_simple_keywords(text: str) -> List[str]:
    """
    簡易的に重要語候補を取り出す
    / 简单提取关键词候选
    """
    if not text:
        return []

    tokens = re.findall(r"[一-龯ぁ-んァ-ヴーA-Za-z0-9・＝=]{2,}", text)
    tokens = [t.strip("・＝=") for t in tokens if len(t.strip("・＝=")) >= 2]
    return unique_keep_order(tokens)


def normalize_predicate(predicate: str) -> str:
    """検索ノイズになる predicate を整理 / 清理会污染检索的 predicate"""
    p = (predicate or "").strip()

    bad_predicates = {
        "is", "are", "was", "were", "be", "been", "being",
        "has", "have", "had",
        "do", "does", "did",
        "identity", "state", "role", "action", "relation", "function",
        "ally", "adversary", "authority"
    }
    if p.lower() in bad_predicates:
        return ""

    return p


def build_focus_hints(item: Dict[str, Any]) -> List[str]:
    """item_type + verification_focus に応じた hint を返す / 按 item_type + verification_focus 返回提示词"""
    item_type = item.get("item_type", "")
    focus = item.get("verification_focus", "")
    return FOCUS_HINTS_BY_TYPE_AND_FOCUS.get((item_type, focus), [])


def build_event_query_hints(item: Dict[str, Any]) -> List[str]:
    """
    event item に対して、predicate 由来の query hint を追加する
    / 对 event item 添加来自 predicate 的 query hints
    """
    if item.get("item_type") != "event":
        return []

    if item.get("verification_focus") != "verify_event_occurrence":
        return []

    predicate = normalize_predicate(item.get("predicate", ""))
    if not predicate:
        return []

    if predicate in EVENT_QUERY_HINTS:
        return EVENT_QUERY_HINTS[predicate]

    return []


# =========================================================
# item から query 構築 / 从 item 构建 query
# =========================================================
def make_query_from_item(item: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    新版 item から検索クエリを構築する
    / 从新版 item 构建检索 query
    """
    claim_text = (item.get("claim_text") or "").strip()
    subject = (item.get("subject") or "").strip()
    predicate = normalize_predicate((item.get("predicate") or "").strip())
    obj = (item.get("object") or "").strip()
    item_type = (item.get("item_type") or "").strip()
    subtype = (item.get("subtype") or "").strip()
    verification_focus = (item.get("verification_focus") or "").strip()

    focus_hints = build_focus_hints(item)
    event_hints = build_event_query_hints(item)

    parts: List[str] = []

    if claim_text:
        parts.append(claim_text)
    if subject:
        parts.append(subject)
    if predicate:
        parts.append(predicate)
    if obj:
        parts.append(obj)

    parts.extend(focus_hints)
    parts.extend(event_hints)

    parts = [p for p in parts if p]
    parts = unique_keep_order(parts)
    query_text = " ".join(parts)

    query_info = {
        "claim_text": claim_text,
        "subject": subject,
        "predicate": predicate,
        "object": obj,
        "item_type": item_type,
        "subtype": subtype,
        "verification_focus": verification_focus,
        "focus_hints": focus_hints,
        "event_hints": event_hints,
        "query_parts": parts,
    }
    return query_text, query_info


# =========================================================
# bonus score / 加分逻辑
# =========================================================
def compute_bonus(item: Dict[str, Any], chunk_text: str) -> float:
    """
    item と chunk_text の文字列一致に基づく簡易ボーナス
    / 基于 item 与 chunk_text 的字符串匹配进行简单加分
    """
    text = chunk_text or ""
    bonus = 0.0

    subject = (item.get("subject") or "").strip()
    obj = (item.get("object") or "").strip()
    predicate = normalize_predicate((item.get("predicate") or "").strip())
    claim_text = (item.get("claim_text") or "").strip()

    is_event = (
        item.get("item_type") == "event"
        and item.get("verification_focus") == "verify_event_occurrence"
    )

    if subject and subject in text:
        bonus += 0.20

    if obj and obj in text:
        bonus += 0.12

    # 一般 predicate bonus
    for kw in split_simple_keywords(predicate):
        if kw in text:
            bonus += 0.06

    # event item は predicate 変体命中を追加で厚く加点
    if is_event and predicate in EVENT_QUERY_HINTS:
        for hint in EVENT_QUERY_HINTS[predicate]:
            if hint in text:
                bonus += 0.10

    # claim_text 关键词
    for kw in split_simple_keywords(claim_text)[:6]:
        if kw in text:
            bonus += 0.02

    # verification_focus hints
    for hint in build_focus_hints(item):
        if hint in text:
            bonus += 0.02

    # event-specific query hints
    if is_event:
        for hint in build_event_query_hints(item):
            if hint in text:
                bonus += 0.03

    return bonus


# =========================================================
# retrieve 本体 / 检索主体
# =========================================================
def retrieve_topk(index, meta: List[Dict[str, Any]], query_vec: np.ndarray, item: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    FAISS で候補を取得し、bonus を足して再順位付けする
    / 用 FAISS 获取候选，再加 bonus 重排
    """
    q = np.expand_dims(query_vec, axis=0)
    scores, indices = index.search(q, CANDIDATE_POOL)

    candidates = []
    for raw_score, idx in zip(scores[0].tolist(), indices[0].tolist()):
        if idx < 0 or idx >= len(meta):
            continue

        record = meta[idx]
        chunk_text = record.get("text", "")
        if is_noise_text(chunk_text):
            continue

        bonus = compute_bonus(item, chunk_text)
        final_score = float(raw_score) + float(bonus)

        candidates.append({
            "faiss_index": idx,
            "score_raw": float(raw_score),
            "score_bonus": float(bonus),
            "score_final": final_score,
            "chunk_id": record.get("chunk_id"),
            "chapter_index": record.get("chapter_index"),
            "chapter_title": record.get("chapter_title"),
            "paragraph_index": record.get("paragraph_index"),
            "text": chunk_text,
            "source_path": record.get("source_path"),
        })

    candidates.sort(key=lambda x: x["score_final"], reverse=True)
    return candidates[:TOPK]


def retrieve_for_item(index, meta: List[Dict[str, Any]], item: Dict[str, Any]) -> Dict[str, Any]:
    """
    1 item について retrieve する
    / 对单个 item 执行检索
    """
    query_text, query_info = make_query_from_item(item)
    query_vec = embed_query(query_text)
    top_chunks = retrieve_topk(index, meta, query_vec, item)

    result = {
        "item_id": item.get("item_id"),
        "candidate_id": item.get("candidate_id"),
        "claim_id": item.get("claim_id"),
        "source_id": item.get("source_id"),

        "item_type": item.get("item_type"),
        "subtype": item.get("subtype"),
        "verification_focus": item.get("verification_focus"),

        "claim_text": item.get("claim_text"),
        "subject": item.get("subject"),
        "predicate": normalize_predicate(item.get("predicate", "")),
        "object": item.get("object"),

        "difficulty": item.get("difficulty"),
        "evidence_expectation": item.get("evidence_expectation"),
        "priority": item.get("priority"),
        "processable": item.get("processable"),

        "query_text": query_text,
        "query_info": query_info,

        "retrieved_topk": top_chunks,
        "topk": len(top_chunks),
    }
    return result


# =========================================================
# item ごとの保存 / 保存每个 item 的结果
# =========================================================
def process_one_item(index, meta: List[Dict[str, Any]], item: Dict[str, Any]) -> Dict[str, Any]:
    """
    item を1件処理して結果ファイルを保存する
    / 处理单个 item 并保存结果文件
    """
    result = retrieve_for_item(index, meta, item)

    item_id = item.get("item_id", "unknown_item")
    out_path = OUT_DIR / f"phase1_retrieve_{item_id}.json"
    dump_json(out_path, result)

    manifest_row = {
        "item_id": item.get("item_id"),
        "claim_id": item.get("claim_id"),
        "item_type": item.get("item_type"),
        "subtype": item.get("subtype"),
        "verification_focus": item.get("verification_focus"),
        "claim_text": item.get("claim_text"),
        "output_path": str(out_path),
        "topk": result.get("topk", 0),
    }
    return manifest_row


# =========================================================
# main
# =========================================================
def main():
    """
    新版 item 向け Phase1 1-1 retrieve のメイン処理
    / 面向新版 item 的 Phase1 1-1 检索主处理
    """
    if not ITEMS_PATH.exists():
        raise FileNotFoundError(f"Items file not found: {ITEMS_PATH}")
    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError(f"FAISS index not found: {FAISS_INDEX_PATH}")
    if not FAISS_META_PATH.exists():
        raise FileNotFoundError(f"FAISS meta not found: {FAISS_META_PATH}")

    print(f"[INFO] Loading items: {ITEMS_PATH}")
    items = load_phase1_items(ITEMS_PATH)

    print(f"[INFO] Loading FAISS index: {FAISS_INDEX_PATH}")
    index = faiss.read_index(str(FAISS_INDEX_PATH))

    print(f"[INFO] Loading FAISS meta: {FAISS_META_PATH}")
    meta = load_meta(FAISS_META_PATH)

    manifest = []

    for i, item in enumerate(items, start=1):
        item_id = item.get("item_id", f"unknown_{i}")
        print(f"[{i}/{len(items)}] Retrieving for {item_id} ...")
        row = process_one_item(index, meta, item)
        manifest.append(row)

    dump_json(MANIFEST_PATH, manifest)
    print(f"[DONE] Manifest saved to: {MANIFEST_PATH}")
    print(f"[DONE] Total processed items: {len(manifest)}")


if __name__ == "__main__":
    main()