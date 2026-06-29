from __future__ import annotations
import sys
from pathlib import Path
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import faiss
import numpy as np
import torch
from transformers import BertJapaneseTokenizer, BertModel


# =========================
# Paths
# =========================

SCRIPT_DIR = Path(__file__).resolve().parent
PHASE2_DIR = SCRIPT_DIR.parent
ROOT = PHASE2_DIR.parent

# Allow importing phase2_config.py from phase2/
sys.path.append(str(PHASE2_DIR))

PHASE0_DIR = ROOT / "phase0"
PHASE1_DIR = ROOT / "phase1"

UNRESOLVED_ROOT = SCRIPT_DIR / "unresolved"

UNRESOLVED_RAW_PATH = (
    UNRESOLVED_ROOT
    / "inputs"
    / "unresolved_mentions_raw.json"
)

FAISS_INDEX_PATH = PHASE0_DIR / "faiss_index" / "phase0_faiss.index"
FAISS_META_PATH = PHASE0_DIR / "faiss_index" / "phase0_faiss_meta.json"

KG_INDEX_PATH = (
    PHASE1_DIR
    / "phase1_kg_rag"
    / "outputs"
    / "kg_retrieval_index.json"
)

OUT_DIR = UNRESOLVED_ROOT / "retrieval"
LOG_DIR = UNRESOLVED_ROOT / "logs"

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = LOG_DIR / "unresolved_retrieve_manifest.json"
SUMMARY_PATH = LOG_DIR / "unresolved_retrieve_manifest_summary.json"
COMBINED_OUTPUT_PATH = OUT_DIR / "unresolved_retrieved_chunks.json"


# =========================
# Model / retrieval settings
# =========================

MODEL_NAME = "cl-tohoku/bert-base-japanese-v3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOPK = 8
CANDIDATE_POOL = 24

MAX_MATCHED_NODES = 6
MAX_NEIGHBOR_EDGES = 24
MAX_KG_RELATED_CHUNKS = 24
MAX_QUERY_KEYWORDS_FOR_NODE_MATCH = 8

MIN_KG_MATCH_SCORE = 0.70
MIN_KG_CHUNK_LEXICAL_OVERLAP = 0.05

MIN_VECTOR_ONLY_KEEP = 4
MAX_KG_DIRECT_ONLY_KEEP = 3
MAX_KG_NEIGHBOR_ONLY_KEEP = 1

FOCUS_EDGE_TYPES = {
    "ally",
    "adversary",
    "authority",
    "target",
    "participates_in",
    "next_event",
    "constrained_by",
}


# unresolved 専用なので、通常 item の focus hint は使わない。
FOCUS_HINTS_BY_TYPE_AND_FOCUS: Dict[Tuple[str, str], List[str]] = {}
EVENT_QUERY_HINTS: Dict[str, List[str]] = {}


NODE_MATCH_STOPWORDS = {
    "正体", "身分", "誰", "人物",
    "役割", "肩書", "立場",
    "状態", "損傷", "負傷", "異常",
    "変化", "覚醒", "回復", "硬直",
    "行動", "戦闘", "使用", "支援",
    "任務", "権限", "所属",
    "編制", "装備", "仕様",
    "追撃", "索敵", "制圧",
    "定義", "意味", "とは", "何",
    "機能", "用途", "働き",
    "制約", "条件", "制限", "不可",
    "関係", "対立", "協力", "支配",
    "発生", "出来事", "起きる", "明かす",
    "未解明", "不明", "謎", "未解決",
    "規則", "ルール", "法則",
    "場合", "とき",
    "仕組み", "埋め込む", "組み込む", "作動",
}


def normalize_text(text: str) -> str:
    if text is None:
        return ""

    text = str(text).strip().lower()
    text = re.sub(r"\s+", "", text)
    text = text.replace("　", "")
    text = text.replace("「", "").replace("」", "")
    text = text.replace("『", "").replace("』", "")
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("《", "").replace("》", "")
    text = text.replace("〈", "").replace("〉", "")
    text = text.replace("“", "").replace("”", "")
    text = text.replace("‘", "").replace("’", "")
    return text


NORMALIZED_NODE_MATCH_STOPWORDS = {
    normalize_text(x) for x in NODE_MATCH_STOPWORDS
}


PREFERRED_NODE_TYPES_BY_ITEM_TYPE = {
    "unresolved": {"Character", "Organization", "Concept", "Event", "WorldRule"},
}

SECONDARY_NODE_TYPES_BY_ITEM_TYPE = {
    "unresolved": set(),
}


tokenizer = BertJapaneseTokenizer.from_pretrained(MODEL_NAME)
model = BertModel.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()


# =========================
# Basic utilities
# =========================

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_meta(path: Path) -> List[Dict[str, Any]]:
    meta = load_json(path)
    if not isinstance(meta, list):
        raise ValueError(f"Expected FAISS meta list at {path}, got {type(meta)}")
    return meta


def normalize_chunk_id(chunk_id: Any) -> str:
    if chunk_id is None:
        return ""

    chunk_id = str(chunk_id).strip()

    if chunk_id.startswith("chunk_"):
        return chunk_id[len("chunk_"):]

    return chunk_id


def unique_keep_order(seq: List[str]) -> List[str]:
    seen = set()
    out = []

    for x in seq:
        if x and x not in seen:
            seen.add(x)
            out.append(x)

    return out


def is_noise_text(text: str) -> bool:
    if not text:
        return True

    stripped = text.strip()
    if not stripped:
        return True

    no_symbols = re.sub(r"[\s\W_]+", "", stripped)
    return len(no_symbols) == 0


def split_simple_keywords(text: str) -> List[str]:
    if not text:
        return []

    tokens = re.findall(r"[一-龯ぁ-んァ-ヴーA-Za-z0-9・＝=]{2,}", text)
    tokens = [t.strip("・＝=") for t in tokens if len(t.strip("・＝=")) >= 2]
    return unique_keep_order(tokens)


def normalize_predicate(predicate: str) -> str:
    p = (predicate or "").strip()

    bad_predicates = {
        "is", "are", "was", "were", "be", "been", "being",
        "has", "have", "had",
        "do", "does", "did",
        "identity", "state", "role", "action", "relation", "function",
        "ally", "adversary", "authority",
    }

    if p.lower() in bad_predicates:
        return ""

    return p


def safe_get_text_from_chunk_node(chunk_node: Dict[str, Any]) -> str:
    for key in ["text", "content", "body", "chunk_text", "summary", "description"]:
        value = chunk_node.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


# =========================
# Load unresolved
# =========================

def load_unresolved_raw(path: Path) -> List[Dict[str, Any]]:
    data = load_json(path)

    if not isinstance(data, dict):
        raise ValueError(f"Expected dict at {path}, got {type(data)}")

    unresolved_mentions = data.get("unresolved_mentions", [])

    if not isinstance(unresolved_mentions, list):
        raise ValueError("Expected unresolved_mentions to be a list.")

    return unresolved_mentions


def convert_unresolved_to_item(unresolved: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert one unresolved mention into a retrieval item.

    Important:
    - This is not evidence verification.
    - This is only evidence/context attachment for later Phase3 prose generation.
    - unresolved_text and story_bible_evidence_text are kept separately
      to avoid duplicate query text.
    """
    unresolved_id = unresolved.get("unresolved_id")
    unresolved_text = unresolved.get("unresolved_text", "")

    original_item = unresolved.get("original_item", {})
    story_bible_evidence = []

    if isinstance(original_item, dict):
        story_bible_evidence = original_item.get("evidence", [])

    evidence_texts = []
    if isinstance(story_bible_evidence, list):
        for ev in story_bible_evidence:
            if isinstance(ev, dict) and ev.get("text"):
                evidence_texts.append(ev.get("text"))

    story_bible_evidence_text = " ".join(evidence_texts).strip()

    return {
        "item_id": unresolved_id,
        "unresolved_id": unresolved_id,
        "unresolved_text": unresolved_text,

        "item_type": "unresolved",
        "subtype": "story_bible_unresolved",
        "verification_focus": "retrieve_unresolved_context",

        # Existing retrieval functions use these fields.
        # claim_text does not include unresolved_text again,
        # because make_query_from_item will add unresolved_text separately.
        "claim_text": story_bible_evidence_text,
        "subject": unresolved_text,
        "predicate": "",
        "object": "",

        # Keep original information.
        "source": unresolved.get("source"),
        "original_item": original_item,
        "story_bible_evidence": story_bible_evidence,
        "story_bible_evidence_text": story_bible_evidence_text,
    }


# =========================
# Embedding
# =========================

def mean_pooling(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    input_mask_expanded = (
        attention_mask.unsqueeze(-1)
        .expand(last_hidden_state.size())
        .float()
    )
    sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


@torch.no_grad()
def embed_query(text: str) -> np.ndarray:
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

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm

    return vec


# =========================
# Query / scoring
# =========================

def build_focus_hints(item: Dict[str, Any]) -> List[str]:
    item_type = item.get("item_type", "")
    focus = item.get("verification_focus", "")
    return FOCUS_HINTS_BY_TYPE_AND_FOCUS.get((item_type, focus), [])


def build_event_query_hints(item: Dict[str, Any]) -> List[str]:
    return []


def make_query_from_item(item: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    Build query for unresolved evidence attachment.

    This step is not judgement.
    Therefore, do not add artificial hints such as 謎 / 未解決 / 不明.
    Use only unresolved_text and its original Story Bible evidence text.
    """
    unresolved_text = (item.get("unresolved_text") or "").strip()
    story_bible_evidence_text = (
        item.get("story_bible_evidence_text")
        or item.get("claim_text")
        or ""
    ).strip()

    parts = unique_keep_order([
        unresolved_text,
        story_bible_evidence_text,
    ])

    query_text = " ".join([p for p in parts if p])

    query_info = {
        "claim_text": story_bible_evidence_text,
        "subject": unresolved_text,
        "predicate": "",
        "object": "",
        "item_type": "unresolved",
        "subtype": item.get("subtype", ""),
        "verification_focus": item.get("verification_focus", ""),
        "focus_hints": [],
        "event_hints": [],
        "query_parts": parts,
    }

    return query_text, query_info


def compute_bonus(item: Dict[str, Any], chunk_text: str) -> float:
    text = chunk_text or ""
    bonus = 0.0

    subject = (item.get("subject") or "").strip()
    obj = (item.get("object") or "").strip()
    predicate = normalize_predicate((item.get("predicate") or "").strip())
    claim_text = (item.get("claim_text") or "").strip()

    if subject and subject in text:
        bonus += 0.25

    if obj and obj in text:
        bonus += 0.12

    for kw in split_simple_keywords(predicate):
        if kw in text:
            bonus += 0.06

    for kw in split_simple_keywords(claim_text)[:8]:
        if kw in text:
            bonus += 0.03

    return bonus


def keyword_set_for_overlap(text: str) -> set:
    kws = split_simple_keywords(text)
    out = set()

    for kw in kws:
        norm = normalize_text(kw)

        if not norm:
            continue

        if norm in NORMALIZED_NODE_MATCH_STOPWORDS:
            continue

        if len(norm) < 2:
            continue

        out.add(norm)

    return out


def calc_lexical_overlap(item: Dict[str, Any], chunk_text: str) -> float:
    parts = []

    for key in ["claim_text", "subject", "predicate", "object"]:
        value = item.get(key)

        if isinstance(value, str) and value.strip():
            if key == "predicate":
                value = normalize_predicate(value)

            if value:
                parts.append(value)

    item_text = " ".join(parts)

    item_kws = keyword_set_for_overlap(item_text)
    chunk_kws = keyword_set_for_overlap(chunk_text)

    if not item_kws:
        return 0.0

    hit = item_kws & chunk_kws
    return len(hit) / max(len(item_kws), 1)


# =========================
# Vector candidates
# =========================

def build_meta_by_chunk_id(meta: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out = {}

    for record in meta:
        raw_chunk_id = record.get("chunk_id")
        norm_chunk_id = normalize_chunk_id(raw_chunk_id)

        if not norm_chunk_id:
            continue

        new_record = dict(record)
        new_record["raw_chunk_id"] = raw_chunk_id
        new_record["normalized_chunk_id"] = norm_chunk_id

        out[norm_chunk_id] = new_record

    return out


def make_vector_candidate(
    record: Dict[str, Any],
    faiss_index: int,
    raw_score: float,
    bonus: float,
    vector_rank: int,
) -> Dict[str, Any]:
    raw_chunk_id = record.get("chunk_id")
    norm_chunk_id = normalize_chunk_id(raw_chunk_id)

    final_score = float(raw_score) + float(bonus)

    return {
        "faiss_index": faiss_index,
        "vector_rank": vector_rank,
        "score_raw": float(raw_score),
        "score_bonus": float(bonus),
        "score_final": final_score,
        "vector_score_final": final_score,

        "chunk_id": norm_chunk_id,
        "raw_chunk_id": raw_chunk_id,
        "normalized_chunk_id": norm_chunk_id,

        "chapter_index": record.get("chapter_index"),
        "chapter_title": record.get("chapter_title") or record.get("chapter"),
        "section": record.get("section"),
        "paragraph_index": record.get("paragraph_index"),
        "text": record.get("text", ""),
        "source_path": record.get("source_path"),

        "retrieval_sources": ["vector"],
        "candidate_origin": "vector",
    }


def retrieve_vector_candidates(
    index,
    meta: List[Dict[str, Any]],
    query_vec: np.ndarray,
    item: Dict[str, Any],
    pool_size: int = CANDIDATE_POOL,
) -> List[Dict[str, Any]]:
    q = np.expand_dims(query_vec, axis=0)
    scores, indices = index.search(q, pool_size)

    candidates = []

    for raw_score, idx in zip(scores[0].tolist(), indices[0].tolist()):
        if idx < 0 or idx >= len(meta):
            continue

        record = meta[idx]
        chunk_text = record.get("text", "")

        if is_noise_text(chunk_text):
            continue

        bonus = compute_bonus(item, chunk_text)

        candidates.append(
            make_vector_candidate(
                record=record,
                faiss_index=idx,
                raw_score=float(raw_score),
                bonus=float(bonus),
                vector_rank=-1,
            )
        )

    candidates.sort(key=lambda x: x["score_final"], reverse=True)

    for rank, cand in enumerate(candidates, start=1):
        cand["vector_rank"] = rank

    return candidates


# =========================
# KG node matching
# =========================

def get_allowed_node_types(item_type: str) -> Tuple[set, set]:
    preferred = PREFERRED_NODE_TYPES_BY_ITEM_TYPE.get(item_type, set())
    secondary = SECONDARY_NODE_TYPES_BY_ITEM_TYPE.get(item_type, set())
    return preferred, secondary


def node_type_score_multiplier(item_type: str, node_type: str) -> float:
    preferred, secondary = get_allowed_node_types(item_type)

    if node_type in preferred:
        return 1.00

    if node_type in secondary:
        return 0.75

    return 0.45


def build_item_match_text(item: Dict[str, Any], query_info: Dict[str, Any]) -> str:
    parts = []

    for key in ["claim_text", "subject", "predicate", "object"]:
        value = item.get(key)

        if isinstance(value, str) and value.strip():
            if key == "predicate":
                value = normalize_predicate(value)
            if value:
                parts.append(value)

    for value in query_info.get("query_parts", []):
        if isinstance(value, str) and value.strip():
            parts.append(value)

    return " ".join(unique_keep_order(parts))


def build_node_match_terms(
    item: Dict[str, Any],
    query_info: Dict[str, Any],
) -> List[str]:
    terms = []

    subject = (item.get("subject") or "").strip()
    obj = (item.get("object") or "").strip()
    claim_text = (item.get("claim_text") or "").strip()

    if subject:
        terms.append(subject)

    if obj:
        terms.append(obj)

    for kw in split_simple_keywords(claim_text):
        norm_kw = normalize_text(kw)

        if not norm_kw:
            continue

        if norm_kw in NORMALIZED_NODE_MATCH_STOPWORDS:
            continue

        if len(norm_kw) < 3:
            continue

        terms.append(kw)

        if len(terms) >= MAX_QUERY_KEYWORDS_FOR_NODE_MATCH:
            break

    return unique_keep_order(terms)


def compact_node_for_output(
    node: Dict[str, Any],
    match_score: float,
    match_reason: str,
) -> Dict[str, Any]:
    return {
        "node_id": node.get("id"),
        "node_type": node.get("type"),
        "name": (
            node.get("name")
            or node.get("label")
            or node.get("title")
            or node.get("name_for_match")
        ),
        "description": node.get("description"),
        "source_category": node.get("source_category"),
        "source_index": node.get("source_index"),
        "match_score": float(match_score),
        "match_reason": match_reason,
    }


def match_kg_nodes(
    item: Dict[str, Any],
    query_info: Dict[str, Any],
    kg_index: Dict[str, Any],
) -> List[Dict[str, Any]]:
    nodes_by_id = kg_index["nodes_by_id"]
    content_nodes = kg_index["content_nodes"]
    node_name_index = kg_index.get("node_name_index", {})

    item_type = item.get("item_type") or ""
    preferred_types, secondary_types = get_allowed_node_types(item_type)

    item_match_text = build_item_match_text(item, query_info)
    norm_item_text = normalize_text(item_match_text)
    match_terms = build_node_match_terms(item, query_info)

    subject_norm = normalize_text(item.get("subject") or "")
    object_norm = normalize_text(item.get("object") or "")

    matched = {}

    def is_allowed_node_type(node_type: str) -> bool:
        if node_type in preferred_types:
            return True
        if node_type in secondary_types:
            return True
        return False

    def add_match(node_id: str, score: float, reason: str) -> None:
        if node_id not in nodes_by_id:
            return

        node = nodes_by_id[node_id]
        node_type = node.get("type")

        if node_type == "Chunk":
            return

        if not is_allowed_node_type(node_type):
            score *= 0.45

        score *= node_type_score_multiplier(item_type, node_type)

        if score < MIN_KG_MATCH_SCORE:
            return

        old = matched.get(node_id)

        if old is None or score > old["match_score"]:
            matched[node_id] = compact_node_for_output(node, score, reason)

    for term in match_terms:
        norm_term = normalize_text(term)

        if not norm_term:
            continue

        if norm_term in node_name_index:
            for node_id in node_name_index[norm_term]:
                node = nodes_by_id.get(node_id, {})
                node_type = node.get("type")

                if norm_term == subject_norm:
                    score = 1.40
                    reason = f"exact_subject_match:{term}"
                elif norm_term == object_norm:
                    score = 1.30
                    reason = f"exact_object_match:{term}"
                else:
                    score = 1.05
                    reason = f"exact_name_index_match:{term}"

                if node_type in preferred_types:
                    score += 0.15

                add_match(node_id, score, reason)

    for node in content_nodes:
        node_id = node.get("id")

        if not node_id:
            continue

        node_type = node.get("type")

        node_name = (
            node.get("name")
            or node.get("label")
            or node.get("title")
            or node.get("name_for_match")
            or ""
        )
        node_text_for_match = node.get("text_for_match") or node_name

        norm_node_name = normalize_text(node_name)
        norm_node_text = normalize_text(node_text_for_match)

        if not norm_node_name:
            continue

        if norm_node_name in norm_item_text:
            if norm_node_name == subject_norm:
                score = 1.30
                reason = f"node_name_in_claim_subject:{node_name}"
            elif norm_node_name == object_norm:
                score = 1.20
                reason = f"node_name_in_claim_object:{node_name}"
            else:
                score = 0.95
                reason = f"node_name_in_claim:{node_name}"

            if node_type in preferred_types:
                score += 0.10

            add_match(node_id, score, reason)

        for term in match_terms:
            norm_term = normalize_text(term)

            if not norm_term or len(norm_term) < 4:
                continue

            if norm_term in norm_node_text:
                score = 0.72

                if node_type in preferred_types:
                    score += 0.08

                add_match(node_id, score, f"long_item_term_in_node_text:{term}")

    out = list(matched.values())
    out.sort(key=lambda x: x["match_score"], reverse=True)

    return out[:MAX_MATCHED_NODES]


# =========================
# KG related chunks
# =========================

def compact_edge_for_output(
    edge: Dict[str, Any],
    nodes_by_id: Dict[str, Any],
    matched_node_id: str,
) -> Dict[str, Any]:
    source = edge.get("source")
    target = edge.get("target")

    source_node = nodes_by_id.get(source, {})
    target_node = nodes_by_id.get(target, {})

    return {
        "edge_id": edge.get("id"),
        "edge_type": edge.get("type"),
        "source": source,
        "source_type": source_node.get("type"),
        "source_name": (
            source_node.get("name")
            or source_node.get("label")
            or source_node.get("title")
        ),
        "target": target,
        "target_type": target_node.get("type"),
        "target_name": (
            target_node.get("name")
            or target_node.get("label")
            or target_node.get("title")
        ),
        "matched_node_id": matched_node_id,
    }


def expand_neighbor_edges(
    kg_matched_nodes: List[Dict[str, Any]],
    kg_index: Dict[str, Any],
) -> List[Dict[str, Any]]:
    nodes_by_id = kg_index["nodes_by_id"]
    edges_by_node = kg_index["edges_by_node"]

    results = []
    seen_edge_ids = set()

    for matched in kg_matched_nodes:
        node_id = matched["node_id"]
        edge_pack = edges_by_node.get(node_id, {})
        edges = edge_pack.get("both", [])

        for edge in edges:
            edge_type = edge.get("type")
            edge_id = edge.get("id")

            if edge_type not in FOCUS_EDGE_TYPES:
                continue

            if edge_id in seen_edge_ids:
                continue

            seen_edge_ids.add(edge_id)
            results.append(compact_edge_for_output(edge, nodes_by_id, node_id))

            if len(results) >= MAX_NEIGHBOR_EDGES:
                return results

    return results


def collect_neighbor_node_ids(
    kg_neighbor_edges: List[Dict[str, Any]],
    matched_node_ids: List[str],
    kg_index: Dict[str, Any],
) -> List[str]:
    nodes_by_id = kg_index["nodes_by_id"]
    matched_set = set(matched_node_ids)

    neighbor_ids = []

    for edge in kg_neighbor_edges:
        edge_type = edge.get("edge_type")

        if edge_type == "mentions":
            continue

        source = edge.get("source")
        target = edge.get("target")

        for node_id in [source, target]:
            if not node_id:
                continue
            if node_id in matched_set:
                continue
            if node_id not in nodes_by_id:
                continue
            if nodes_by_id[node_id].get("type") == "Chunk":
                continue

            neighbor_ids.append(node_id)

    return unique_keep_order(neighbor_ids)


def build_chunk_candidate_from_meta_or_node(
    chunk_id: str,
    meta_by_chunk_id: Dict[str, Dict[str, Any]],
    chunks_by_id: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    raw_chunk_id = str(chunk_id)
    norm_chunk_id = normalize_chunk_id(raw_chunk_id)

    if norm_chunk_id in meta_by_chunk_id:
        record = meta_by_chunk_id[norm_chunk_id]
        text = record.get("text", "")

        if is_noise_text(text):
            return None

        return {
            "chunk_id": norm_chunk_id,
            "raw_chunk_id": raw_chunk_id,
            "normalized_chunk_id": norm_chunk_id,
            "kg_chunk_node_id": raw_chunk_id if raw_chunk_id.startswith("chunk_") else None,
            "chapter_index": record.get("chapter_index"),
            "chapter_title": record.get("chapter_title") or record.get("chapter"),
            "section": record.get("section"),
            "paragraph_index": record.get("paragraph_index"),
            "text": text,
            "source_path": record.get("source_path"),
        }

    if raw_chunk_id in chunks_by_id:
        chunk_node = chunks_by_id[raw_chunk_id]
        text = safe_get_text_from_chunk_node(chunk_node)

        if is_noise_text(text):
            return None

        return {
            "chunk_id": norm_chunk_id,
            "raw_chunk_id": raw_chunk_id,
            "normalized_chunk_id": norm_chunk_id,
            "kg_chunk_node_id": raw_chunk_id,
            "chapter_index": chunk_node.get("chapter_index"),
            "chapter_title": chunk_node.get("chapter_title") or chunk_node.get("title"),
            "section": chunk_node.get("section"),
            "paragraph_index": chunk_node.get("paragraph_index"),
            "text": text,
            "source_path": chunk_node.get("source_path"),
        }

    prefixed_chunk_id = f"chunk_{norm_chunk_id}"

    if prefixed_chunk_id in chunks_by_id:
        chunk_node = chunks_by_id[prefixed_chunk_id]
        text = safe_get_text_from_chunk_node(chunk_node)

        if is_noise_text(text):
            return None

        return {
            "chunk_id": norm_chunk_id,
            "raw_chunk_id": raw_chunk_id,
            "normalized_chunk_id": norm_chunk_id,
            "kg_chunk_node_id": prefixed_chunk_id,
            "chapter_index": chunk_node.get("chapter_index"),
            "chapter_title": chunk_node.get("chapter_title") or chunk_node.get("title"),
            "section": chunk_node.get("section"),
            "paragraph_index": chunk_node.get("paragraph_index"),
            "text": text,
            "source_path": chunk_node.get("source_path"),
        }

    return None


def get_mentions_for_target(
    target_node_id: str,
    kg_index: Dict[str, Any],
) -> List[Dict[str, Any]]:
    mentions_by_target = kg_index.get("mentions_by_target", {})
    return mentions_by_target.get(target_node_id, [])


def collect_kg_related_chunks(
    kg_matched_nodes: List[Dict[str, Any]],
    kg_neighbor_edges: List[Dict[str, Any]],
    kg_index: Dict[str, Any],
    meta_by_chunk_id: Dict[str, Dict[str, Any]],
    item: Dict[str, Any],
) -> List[Dict[str, Any]]:
    nodes_by_id = kg_index["nodes_by_id"]
    chunks_by_id = kg_index["chunks_by_id"]

    matched_node_ids = [n["node_id"] for n in kg_matched_nodes]
    matched_score_by_id = {
        n["node_id"]: float(n.get("match_score", 0.0))
        for n in kg_matched_nodes
    }

    neighbor_node_ids = collect_neighbor_node_ids(
        kg_neighbor_edges=kg_neighbor_edges,
        matched_node_ids=matched_node_ids,
        kg_index=kg_index,
    )

    chunk_records_by_id = {}

    def add_chunks_from_node(
        node_id: str,
        relation_scope: str,
        base_score: float,
    ) -> None:
        mentions = get_mentions_for_target(node_id, kg_index)

        if not mentions:
            return

        node = nodes_by_id.get(node_id, {})
        node_name = (
            node.get("name")
            or node.get("label")
            or node.get("title")
            or node.get("name_for_match")
        )

        for mention in mentions:
            mention_chunk_id = mention.get("chunk_id")

            if not mention_chunk_id:
                continue

            base_chunk = build_chunk_candidate_from_meta_or_node(
                chunk_id=str(mention_chunk_id),
                meta_by_chunk_id=meta_by_chunk_id,
                chunks_by_id=chunks_by_id,
            )

            if base_chunk is None:
                continue

            chunk_text = base_chunk.get("text", "")
            lexical_overlap = calc_lexical_overlap(item, chunk_text)

            if (
                relation_scope == "neighbor_node"
                and lexical_overlap < MIN_KG_CHUNK_LEXICAL_OVERLAP
            ):
                continue

            norm_chunk_id = base_chunk["normalized_chunk_id"]
            node_match_score = matched_score_by_id.get(node_id, 0.4)

            if relation_scope == "matched_node":
                kg_score = base_score + node_match_score + lexical_overlap
            else:
                kg_score = base_score + node_match_score * 0.5 + lexical_overlap

            kg_reason = {
                "target_node_id": node_id,
                "target_node_type": node.get("type"),
                "target_node_name": node_name,
                "relation_scope": relation_scope,
                "mention_edge_id": mention.get("edge_id"),
                "mention_direction": mention.get("direction"),
                "kg_score": float(kg_score),
                "lexical_overlap": float(lexical_overlap),
            }

            old = chunk_records_by_id.get(norm_chunk_id)

            if old is None:
                new_record = dict(base_chunk)
                new_record.update({
                    "kg_rank": -1,
                    "kg_score": float(kg_score),
                    "kg_lexical_overlap": float(lexical_overlap),
                    "retrieval_sources": ["kg"],
                    "candidate_origin": "kg",
                    "kg_match_reasons": [kg_reason],
                })
                chunk_records_by_id[norm_chunk_id] = new_record
            else:
                old["kg_match_reasons"].append(kg_reason)
                old["kg_lexical_overlap"] = max(
                    float(old.get("kg_lexical_overlap", 0.0) or 0.0),
                    float(lexical_overlap),
                )
                if kg_score > old.get("kg_score", 0.0):
                    old["kg_score"] = float(kg_score)

    for node_id in matched_node_ids:
        add_chunks_from_node(
            node_id=node_id,
            relation_scope="matched_node",
            base_score=1.00,
        )

    for node_id in neighbor_node_ids:
        add_chunks_from_node(
            node_id=node_id,
            relation_scope="neighbor_node",
            base_score=0.35,
        )

    out = list(chunk_records_by_id.values())
    out.sort(
        key=lambda x: (
            float(x.get("kg_score", 0.0) or 0.0),
            float(x.get("kg_lexical_overlap", 0.0) or 0.0),
        ),
        reverse=True,
    )

    for rank, cand in enumerate(out, start=1):
        cand["kg_rank"] = rank

    return out[:MAX_KG_RELATED_CHUNKS]


# =========================
# Merge / rerank
# =========================

def merge_and_rerank_candidates(
    vector_pool: List[Dict[str, Any]],
    kg_related_chunks: List[Dict[str, Any]],
    final_topk: int = TOPK,
) -> List[Dict[str, Any]]:
    merged_by_chunk_id = {}

    for cand in vector_pool:
        raw_chunk_id = cand.get("chunk_id")
        norm_chunk_id = normalize_chunk_id(raw_chunk_id)

        if not norm_chunk_id:
            continue

        merged = dict(cand)
        merged["chunk_id"] = norm_chunk_id
        merged["normalized_chunk_id"] = norm_chunk_id
        merged.setdefault("raw_chunk_id", raw_chunk_id)

        merged["retrieval_sources"] = ["vector"]
        merged["candidate_origin"] = "vector"

        merged["kg_score"] = 0.0
        merged["kg_rank"] = None
        merged["kg_match_reasons"] = []
        merged["kg_lexical_overlap"] = 0.0

        merged["merge_priority"] = 2.0
        merged["score_merged"] = 20.0 + float(
            merged.get("vector_score_final", merged.get("score_final", 0.0)) or 0.0
        )

        merged_by_chunk_id[norm_chunk_id] = merged

    for kg_cand in kg_related_chunks:
        raw_chunk_id = kg_cand.get("chunk_id")
        norm_chunk_id = normalize_chunk_id(raw_chunk_id)

        if not norm_chunk_id:
            continue

        kg_score = float(kg_cand.get("kg_score", 0.0) or 0.0)
        kg_lexical_overlap = float(kg_cand.get("kg_lexical_overlap", 0.0) or 0.0)

        relation_scopes = [
            r.get("relation_scope")
            for r in kg_cand.get("kg_match_reasons", [])
            if isinstance(r, dict)
        ]

        has_direct_kg = "matched_node" in relation_scopes
        has_neighbor_kg = "neighbor_node" in relation_scopes and not has_direct_kg

        if norm_chunk_id in merged_by_chunk_id:
            old = merged_by_chunk_id[norm_chunk_id]

            old_sources = old.get("retrieval_sources", [])
            if "kg" not in old_sources:
                old_sources.append("kg")

            old["retrieval_sources"] = old_sources
            old["candidate_origin"] = "vector_plus_kg"

            old["kg_score"] = max(float(old.get("kg_score", 0.0) or 0.0), kg_score)
            old["kg_lexical_overlap"] = max(
                float(old.get("kg_lexical_overlap", 0.0) or 0.0),
                kg_lexical_overlap,
            )
            old["kg_rank"] = kg_cand.get("kg_rank")
            old["kg_match_reasons"] = kg_cand.get("kg_match_reasons", [])

            old["kg_chunk_node_id"] = kg_cand.get("kg_chunk_node_id")
            old["normalized_chunk_id"] = norm_chunk_id
            old["chunk_id"] = norm_chunk_id

            vector_score = float(
                old.get("vector_score_final", old.get("score_final", 0.0)) or 0.0
            )

            old["merge_priority"] = 3.0
            old["score_merged"] = 30.0 + vector_score + old["kg_score"]

        else:
            new_cand = dict(kg_cand)
            new_cand["chunk_id"] = norm_chunk_id
            new_cand["normalized_chunk_id"] = norm_chunk_id
            new_cand.setdefault("raw_chunk_id", raw_chunk_id)

            new_cand["faiss_index"] = None
            new_cand["vector_rank"] = None
            new_cand["score_raw"] = None
            new_cand["score_bonus"] = None
            new_cand["vector_score_final"] = 0.0

            if has_direct_kg:
                merge_priority = 1.5
            elif has_neighbor_kg:
                merge_priority = 0.5
            else:
                merge_priority = 0.4

            new_cand["merge_priority"] = merge_priority
            new_cand["score_merged"] = (
                merge_priority * 10.0 + kg_score + kg_lexical_overlap
            )
            new_cand["score_final"] = new_cand["score_merged"]

            merged_by_chunk_id[norm_chunk_id] = new_cand

    merged = list(merged_by_chunk_id.values())

    both = []
    vector_only = []
    kg_direct_only = []
    kg_neighbor_only = []

    for cand in merged:
        sources = cand.get("retrieval_sources", [])
        reasons = cand.get("kg_match_reasons", [])

        relation_scopes = [
            r.get("relation_scope")
            for r in reasons
            if isinstance(r, dict)
        ]

        if "vector" in sources and "kg" in sources:
            both.append(cand)
        elif "vector" in sources:
            vector_only.append(cand)
        elif "matched_node" in relation_scopes:
            kg_direct_only.append(cand)
        else:
            kg_neighbor_only.append(cand)

    def sort_key(x: Dict[str, Any]) -> Tuple[float, float, float, float]:
        return (
            float(x.get("merge_priority", 0.0) or 0.0),
            float(x.get("score_merged", 0.0) or 0.0),
            float(x.get("vector_score_final", 0.0) or 0.0),
            float(x.get("kg_score", 0.0) or 0.0),
        )

    both.sort(key=sort_key, reverse=True)
    vector_only.sort(key=sort_key, reverse=True)
    kg_direct_only.sort(key=sort_key, reverse=True)
    kg_neighbor_only.sort(key=sort_key, reverse=True)

    final = []

    for cand in both:
        if len(final) < final_topk:
            final.append(cand)

    for cand in vector_only:
        if len(final) >= final_topk:
            break
        if len([x for x in final if "vector" in x.get("retrieval_sources", [])]) < MIN_VECTOR_ONLY_KEEP:
            final.append(cand)

    for cand in kg_direct_only[:MAX_KG_DIRECT_ONLY_KEEP]:
        if len(final) < final_topk:
            final.append(cand)

    for cand in kg_neighbor_only[:MAX_KG_NEIGHBOR_ONLY_KEEP]:
        if len(final) < final_topk:
            final.append(cand)

    remaining = [
        c for c in both + vector_only + kg_direct_only + kg_neighbor_only
        if c not in final
    ]
    remaining.sort(key=sort_key, reverse=True)

    for cand in remaining:
        if len(final) >= final_topk:
            break
        final.append(cand)

    for cand in final:
        cand["score_final"] = float(
            cand.get("score_merged", cand.get("score_final", 0.0)) or 0.0
        )

    final.sort(key=sort_key, reverse=True)

    for rank, cand in enumerate(final, start=1):
        cand["merged_rank"] = rank

    return final


# =========================
# Retrieval
# =========================

def retrieve_for_item(
    index,
    meta: List[Dict[str, Any]],
    meta_by_chunk_id: Dict[str, Dict[str, Any]],
    kg_index: Dict[str, Any],
    item: Dict[str, Any],
) -> Dict[str, Any]:
    query_text, query_info = make_query_from_item(item)
    query_vec = embed_query(query_text)

    vector_pool = retrieve_vector_candidates(
        index=index,
        meta=meta,
        query_vec=query_vec,
        item=item,
        pool_size=CANDIDATE_POOL,
    )

    vector_candidates = vector_pool[:TOPK]

    kg_matched_nodes = match_kg_nodes(
        item=item,
        query_info=query_info,
        kg_index=kg_index,
    )

    kg_neighbor_edges = expand_neighbor_edges(
        kg_matched_nodes=kg_matched_nodes,
        kg_index=kg_index,
    )

    kg_related_chunks = collect_kg_related_chunks(
        kg_matched_nodes=kg_matched_nodes,
        kg_neighbor_edges=kg_neighbor_edges,
        kg_index=kg_index,
        meta_by_chunk_id=meta_by_chunk_id,
        item=item,
    )

    merged_candidates = merge_and_rerank_candidates(
        vector_pool=vector_pool,
        kg_related_chunks=kg_related_chunks,
        final_topk=TOPK,
    )

    both_hits = sum(
        1 for c in merged_candidates
        if "vector" in c.get("retrieval_sources", [])
        and "kg" in c.get("retrieval_sources", [])
    )

    story_bible_evidence_text = (
        item.get("story_bible_evidence_text")
        or item.get("claim_text")
        or ""
    )

    result = {
        "unresolved_id": item.get("unresolved_id"),
        "unresolved_text": item.get("unresolved_text"),
        "item_id": item.get("item_id"),

        "item_type": item.get("item_type"),
        "subtype": item.get("subtype"),
        "verification_focus": item.get("verification_focus"),

        "story_bible_evidence": item.get("story_bible_evidence", []),
        "story_bible_evidence_text": story_bible_evidence_text,
        "original_item": item.get("original_item"),

        "query_text": query_text,
        "query_info": query_info,

        "retrieval_method": "vector_plus_kg_for_unresolved",

        "evidence_attachment_note": {
            "purpose": (
                "Attach relevant source text for unresolved mentions. "
                "This step does not judge whether the unresolved mention is solved."
            ),
            "use_in_next_step": (
                "The next extract step should mainly use story_bible_evidence "
                "and retrieved_topk."
            ),
            "kg_match_required": False,
        },

        "vector_candidates": vector_candidates,
        "vector_candidate_pool_size": len(vector_pool),

        "kg_matched_nodes": kg_matched_nodes,
        "kg_neighbor_edges": kg_neighbor_edges,
        "kg_related_chunks": kg_related_chunks,

        "merged_candidates": merged_candidates,

        "retrieved_topk": merged_candidates,
        "topk": len(merged_candidates),

        "kg_rag_stats": {
            "vector_candidates": len(vector_candidates),
            "vector_candidate_pool_size": len(vector_pool),
            "kg_matched_nodes": len(kg_matched_nodes),
            "kg_neighbor_edges": len(kg_neighbor_edges),
            "kg_related_chunks": len(kg_related_chunks),
            "merged_candidates": len(merged_candidates),
            "both_vector_and_kg_hits": both_hits,
        },
    }

    return result


def process_one_item(
    index,
    meta: List[Dict[str, Any]],
    meta_by_chunk_id: Dict[str, Dict[str, Any]],
    kg_index: Dict[str, Any],
    item: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    result = retrieve_for_item(
        index=index,
        meta=meta,
        meta_by_chunk_id=meta_by_chunk_id,
        kg_index=kg_index,
        item=item,
    )

    item_id = item.get("item_id", "unknown_item")
    out_path = OUT_DIR / f"phase2_unresolved_retrieve_{item_id}.json"
    dump_json(out_path, result)

    stats = result.get("kg_rag_stats", {})

    manifest_row = {
        "unresolved_id": item.get("unresolved_id"),
        "unresolved_text": item.get("unresolved_text"),
        "output_path": str(out_path),
        "topk": result.get("topk", 0),
        "retrieval_method": result.get("retrieval_method"),

        "vector_candidates": stats.get("vector_candidates", 0),
        "vector_candidate_pool_size": stats.get("vector_candidate_pool_size", 0),
        "kg_matched_nodes": stats.get("kg_matched_nodes", 0),
        "kg_neighbor_edges": stats.get("kg_neighbor_edges", 0),
        "kg_related_chunks": stats.get("kg_related_chunks", 0),
        "merged_candidates": stats.get("merged_candidates", 0),
        "both_vector_and_kg_hits": stats.get("both_vector_and_kg_hits", 0),
    }

    return manifest_row, result


# =========================
# Manifest summary
# =========================

def build_manifest_summary(manifest: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(manifest)

    def avg(key: str) -> float:
        if total == 0:
            return 0.0
        return sum(float(row.get(key, 0) or 0) for row in manifest) / total

    zero_kg_match_items = []
    zero_kg_chunk_items = []
    zero_both_hit_items = []

    for row in manifest:
        if int(row.get("kg_matched_nodes", 0) or 0) == 0:
            zero_kg_match_items.append(row.get("unresolved_id"))

        if int(row.get("kg_related_chunks", 0) or 0) == 0:
            zero_kg_chunk_items.append(row.get("unresolved_id"))

        if int(row.get("both_vector_and_kg_hits", 0) or 0) == 0:
            zero_both_hit_items.append(row.get("unresolved_id"))

    return {
        "total_unresolved": total,
        "averages": {
            "avg_vector_candidates": avg("vector_candidates"),
            "avg_kg_matched_nodes": avg("kg_matched_nodes"),
            "avg_kg_neighbor_edges": avg("kg_neighbor_edges"),
            "avg_kg_related_chunks": avg("kg_related_chunks"),
            "avg_merged_candidates": avg("merged_candidates"),
            "avg_both_vector_and_kg_hits": avg("both_vector_and_kg_hits"),
        },
        "quality_checks": {
            "items_with_zero_kg_matched_nodes": zero_kg_match_items,
            "items_with_zero_kg_related_chunks": zero_kg_chunk_items,
            "items_with_zero_both_vector_and_kg_hits": zero_both_hit_items,
            "items_with_zero_kg_matched_nodes_count": len(zero_kg_match_items),
            "items_with_zero_kg_related_chunks_count": len(zero_kg_chunk_items),
            "items_with_zero_both_vector_and_kg_hits_count": len(zero_both_hit_items),
        },
    }


# =========================
# CLI / main
# =========================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KG-RAG retrieval for Story Bible unresolved_mentions."
    )

    parser.add_argument(
        "--unresolved",
        type=str,
        default=str(UNRESOLVED_RAW_PATH),
        help="Path to unresolved_mentions_raw.json",
    )

    parser.add_argument(
        "--faiss-index",
        type=str,
        default=str(FAISS_INDEX_PATH),
        help="Path to phase0_faiss.index",
    )

    parser.add_argument(
        "--faiss-meta",
        type=str,
        default=str(FAISS_META_PATH),
        help="Path to phase0_faiss_meta.json",
    )

    parser.add_argument(
        "--kg-index",
        type=str,
        default=str(KG_INDEX_PATH),
        help="Path to kg_retrieval_index.json",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    unresolved_raw_path = Path(args.unresolved)
    faiss_index_path = Path(args.faiss_index)
    faiss_meta_path = Path(args.faiss_meta)
    kg_index_path = Path(args.kg_index)

    if not unresolved_raw_path.exists():
        raise FileNotFoundError(
            f"Unresolved raw file not found: {unresolved_raw_path}"
        )

    if not faiss_index_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {faiss_index_path}")

    if not faiss_meta_path.exists():
        raise FileNotFoundError(f"FAISS meta not found: {faiss_meta_path}")

    if not kg_index_path.exists():
        raise FileNotFoundError(
            f"KG retrieval index not found: {kg_index_path}\n"
            f"Please run the KG retrieval index builder first."
        )

    print("=" * 80)
    print("[Phase2 unresolved retrieve] KG-RAG evidence attachment")
    print("=" * 80)
    print(f"[Unresolved]  {unresolved_raw_path}")
    print(f"[FAISS index] {faiss_index_path}")
    print(f"[FAISS meta]  {faiss_meta_path}")
    print(f"[KG index]    {kg_index_path}")
    print(f"[Output dir]  {OUT_DIR}")
    print(f"[Device]      {DEVICE}")
    print("-" * 80)

    print("[INFO] Loading unresolved mentions...")
    unresolved_raw = load_unresolved_raw(unresolved_raw_path)
    items = [convert_unresolved_to_item(x) for x in unresolved_raw]

    print("[INFO] Loading FAISS index...")
    index = faiss.read_index(str(faiss_index_path))

    print("[INFO] Loading FAISS meta...")
    meta = load_meta(faiss_meta_path)
    meta_by_chunk_id = build_meta_by_chunk_id(meta)

    print("[INFO] Loading KG retrieval index...")
    kg_index = load_json(kg_index_path)

    required_kg_keys = [
        "nodes_by_id",
        "content_nodes",
        "chunks_by_id",
        "edges_by_node",
        "mentions_by_target",
        "node_name_index",
    ]

    for key in required_kg_keys:
        if key not in kg_index:
            raise ValueError(f"KG retrieval index is missing required key: {key}")

    manifest = []
    combined_results = []

    for i, item in enumerate(items, start=1):
        item_id = item.get("item_id", f"unknown_{i}")
        unresolved_text = item.get("unresolved_text", "")

        print(
            f"[{i}/{len(items)}] Retrieving for {item_id}: {unresolved_text}"
        )

        row, result = process_one_item(
            index=index,
            meta=meta,
            meta_by_chunk_id=meta_by_chunk_id,
            kg_index=kg_index,
            item=item,
        )

        manifest.append(row)
        combined_results.append(result)

    manifest_summary = build_manifest_summary(manifest)

    dump_json(MANIFEST_PATH, manifest)
    dump_json(SUMMARY_PATH, manifest_summary)

    combined_output = {
        "source_unresolved_path": str(unresolved_raw_path),
        "count": len(combined_results),
        "results": combined_results,
    }

    dump_json(COMBINED_OUTPUT_PATH, combined_output)

    print("-" * 80)
    print(f"[DONE] Manifest saved to: {MANIFEST_PATH}")
    print(f"[DONE] Manifest summary saved to: {SUMMARY_PATH}")
    print(f"[DONE] Combined output saved to: {COMBINED_OUTPUT_PATH}")
    print(f"[DONE] Total processed unresolved: {len(manifest)}")
    print("-" * 80)

    print("[Summary]")
    print(f"total_unresolved: {manifest_summary['total_unresolved']}")
    print(
        "avg_kg_matched_nodes: "
        f"{manifest_summary['averages']['avg_kg_matched_nodes']:.2f}"
    )
    print(
        "avg_kg_neighbor_edges: "
        f"{manifest_summary['averages']['avg_kg_neighbor_edges']:.2f}"
    )
    print(
        "avg_kg_related_chunks: "
        f"{manifest_summary['averages']['avg_kg_related_chunks']:.2f}"
    )
    print(
        "avg_both_vector_and_kg_hits: "
        f"{manifest_summary['averages']['avg_both_vector_and_kg_hits']:.2f}"
    )
    print(
        "items_with_zero_kg_matched_nodes_count: "
        f"{manifest_summary['quality_checks']['items_with_zero_kg_matched_nodes_count']}"
    )
    print(
        "items_with_zero_kg_related_chunks_count: "
        f"{manifest_summary['quality_checks']['items_with_zero_kg_related_chunks_count']}"
    )
    print(
        "items_with_zero_both_vector_and_kg_hits_count: "
        f"{manifest_summary['quality_checks']['items_with_zero_both_vector_and_kg_hits_count']}"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()