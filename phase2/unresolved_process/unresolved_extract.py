import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


# =========================
# Paths
# =========================

BASE_DIR = Path(__file__).resolve().parent

UNRESOLVED_ROOT = BASE_DIR / "unresolved"

RETRIEVE_OUTPUT_DIR = UNRESOLVED_ROOT / "retrieval"
EXTRACT_OUTPUT_DIR = UNRESOLVED_ROOT / "extract"
LOG_DIR = UNRESOLVED_ROOT / "logs"

MANIFEST_PATH = LOG_DIR / "unresolved_extract_manifest.json"
SUMMARY_PATH = LOG_DIR / "unresolved_extract_manifest_summary.json"
COMBINED_OUTPUT_PATH = EXTRACT_OUTPUT_DIR / "unresolved_extracted_context.json"

EXTRACT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Settings
# =========================

MAX_UNITS_PER_STORY_BIBLE_EVIDENCE = 3
MAX_UNITS_PER_RETRIEVED_CHUNK = 3
MAX_RETRIEVED_RESULTS = 8
MAX_SELECTED_CONTEXT_UNITS = 8


# =========================
# Basic utilities
# =========================

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def normalize_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def normalize_for_match(text: str) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"\s+", "", text)
    text = text.replace("　", "")
    text = text.replace("「", "").replace("」", "")
    text = text.replace("『", "").replace("』", "")
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("《", "").replace("》", "")
    text = text.replace("〈", "").replace("〉", "")
    text = text.replace("“", "").replace("”", "")
    text = text.replace("‘", "").replace("’", "")
    text = text.replace('"', "")
    text = text.replace("'", "")
    return text


def split_units(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    units: List[str] = []

    for line in lines:
        if len(line) <= 90:
            units.append(line)
        else:
            parts = re.split(r"(?<=[。！？])", line)
            for p in parts:
                p = p.strip()
                if p:
                    units.append(p)

    return units


def unique_keep_order(seq: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []

    for x in seq:
        x = (x or "").strip()
        if not x or x in seen:
            continue

        seen.add(x)
        out.append(x)

    return out


def split_simple_keywords(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    tokens = re.findall(r"[一-龯ぁ-んァ-ヴーA-Za-z0-9・＝=]{2,}", text)
    tokens = [t.strip("・＝=") for t in tokens if len(t.strip("・＝=")) >= 2]
    return unique_keep_order(tokens)


def is_metadata_like_text(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True

    bad_markers = [
        "最終話へ続く",
        "へ続く",
        "続きです",
        "前回の続き",
        "ここまで読んでいただいて",
        "ありがとうございました",
        "完結",
        "次回",
        "拙い文章",
        "その結末は",
        "お楽しみに",
        "ご覧ください",
        "次回へ",
    ]

    return any(m in t for m in bad_markers)


def is_teaser_like_text(text: str) -> bool:
    t = (text or "").strip()

    teaser_patterns = [
        "その結末は",
        "この先",
        "次回",
        "お楽しみに",
        "へ続く",
    ]

    return any(p in t for p in teaser_patterns)


# =========================
# Context scoring
# =========================

CONTEXT_HINT_WORDS = [
    "探して",
    "探す",
    "識別",
    "追跡",
    "収束",
    "降りてきた",
    "投げ込む",
    "封印",
    "施設",
    "設置",
    "鎧",
    "黒い",
    "黒鎧",
    "連絡",
    "起動",
    "発動",
    "記憶",
    "真実",
    "目覚める",
    "禁忌",
    "棺桶",
]


GENERIC_STOPWORDS = {
    "まるで",
    "ように",
    "それ",
    "もの",
    "瞬間",
    "一人",
    "この",
    "その",
    "あの",
    "ため",
    "から",
    "まで",
    "して",
    "いる",
    "いた",
}


def build_match_keywords(
    unresolved_text: str,
    story_bible_evidence_text: str,
) -> List[str]:
    keywords: List[str] = []

    for x in split_simple_keywords(unresolved_text):
        keywords.append(x)

    for x in split_simple_keywords(story_bible_evidence_text):
        keywords.append(x)

    cleaned: List[str] = []

    for kw in keywords:
        norm = normalize_for_match(kw)
        if not norm:
            continue

        if norm in GENERIC_STOPWORDS:
            continue

        if len(norm) < 2:
            continue

        cleaned.append(kw)

    return unique_keep_order(cleaned)


def score_context_unit(
    unit: str,
    unresolved_text: str,
    story_bible_evidence_text: str,
    source_type: str,
    retrieved_rank: int = 999,
) -> Dict[str, Any]:
    score = 0
    labels: List[str] = []
    match_words: List[str] = []

    unit_norm = normalize_for_match(unit)
    unresolved_norm = normalize_for_match(unresolved_text)

    if unresolved_norm and unresolved_norm in unit_norm:
        score += 5
        labels.append("unresolved_text_match")
        match_words.append(unresolved_text)

    keywords = build_match_keywords(
        unresolved_text=unresolved_text,
        story_bible_evidence_text=story_bible_evidence_text,
    )

    keyword_hits = 0

    for kw in keywords:
        kw_norm = normalize_for_match(kw)
        if kw_norm and kw_norm in unit_norm:
            keyword_hits += 1
            match_words.append(kw)

    if keyword_hits > 0:
        score += min(keyword_hits, 5)
        labels.append("evidence_keyword_match")

    hint_hits = []

    for hint in CONTEXT_HINT_WORDS:
        if hint in unit:
            hint_hits.append(hint)

    if hint_hits:
        score += min(len(hint_hits), 3)
        labels.append("context_hint_match")
        match_words.extend(hint_hits)

    if source_type == "story_bible_evidence":
        score += 3
        labels.append("story_bible_evidence_source")

    if source_type == "retrieved_topk":
        if retrieved_rank == 1:
            score += 2
            labels.append("top1_retrieved_chunk")
        elif retrieved_rank <= 3:
            score += 1
            labels.append("top3_retrieved_chunk")

    if len(unit) <= 6:
        score -= 1
        labels.append("too_short_penalty")

    labels = unique_keep_order(labels)
    match_words = unique_keep_order(match_words)

    return {
        "context_score": score,
        "context_labels": labels,
        "match_words": match_words,
    }


def extract_context_units_from_text(
    text: str,
    unresolved_text: str,
    story_bible_evidence_text: str,
    source_type: str,
    retrieved_rank: int = 999,
    max_units: int = 3,
) -> List[Dict[str, Any]]:
    units = split_units(text)
    if not units:
        return []

    scored_units: List[Dict[str, Any]] = []

    for unit in units:
        if is_metadata_like_text(unit) or is_teaser_like_text(unit):
            continue

        info = score_context_unit(
            unit=unit,
            unresolved_text=unresolved_text,
            story_bible_evidence_text=story_bible_evidence_text,
            source_type=source_type,
            retrieved_rank=retrieved_rank,
        )

        if info["context_score"] >= 1:
            scored_units.append({
                "text": unit,
                **info,
            })

    if not scored_units:
        for unit in units:
            if is_metadata_like_text(unit) or is_teaser_like_text(unit):
                continue

            info = score_context_unit(
                unit=unit,
                unresolved_text=unresolved_text,
                story_bible_evidence_text=story_bible_evidence_text,
                source_type=source_type,
                retrieved_rank=retrieved_rank,
            )

            if info["context_score"] >= 0:
                scored_units.append({
                    "text": unit,
                    **info,
                })

    scored_units.sort(
        key=lambda x: (
            x["context_score"],
            len(x.get("match_words", [])),
            len(x.get("text", "")),
        ),
        reverse=True,
    )

    uniq = []
    seen = set()

    for x in scored_units:
        norm = normalize_for_match(x["text"])
        if norm in seen:
            continue

        uniq.append(x)
        seen.add(norm)

    return uniq[:max_units]


# =========================
# Build story bible context
# =========================

def build_story_bible_context_units(
    story_bible_evidence: List[Dict[str, Any]],
    unresolved_text: str,
    story_bible_evidence_text: str,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    for ev_index, ev in enumerate(story_bible_evidence, start=1):
        if not isinstance(ev, dict):
            continue

        text = (ev.get("text") or "").strip()
        if not text:
            continue

        units = extract_context_units_from_text(
            text=text,
            unresolved_text=unresolved_text,
            story_bible_evidence_text=story_bible_evidence_text,
            source_type="story_bible_evidence",
            retrieved_rank=0,
            max_units=MAX_UNITS_PER_STORY_BIBLE_EVIDENCE,
        )

        for unit in units:
            results.append({
                "source_type": "story_bible_evidence",
                "source_index": ev_index,
                "chunk_id": ev.get("chunk_id"),
                "chapter": ev.get("chapter"),
                "title": ev.get("title"),
                "text": unit["text"],
                "context_score": unit["context_score"],
                "context_labels": unit["context_labels"],
                "match_words": unit["match_words"],
            })

    return results


# =========================
# Build retrieved context
# =========================

def get_retrieved_rank(result: Dict[str, Any], fallback_rank: int) -> int:
    for key in ["merged_rank", "vector_rank", "rank"]:
        value = result.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)

    return fallback_rank


def build_retrieved_context_results(
    retrieved_topk: List[Dict[str, Any]],
    unresolved_text: str,
    story_bible_evidence_text: str,
) -> List[Dict[str, Any]]:
    new_results: List[Dict[str, Any]] = []

    for fallback_rank, result in enumerate(
        retrieved_topk[:MAX_RETRIEVED_RESULTS],
        start=1,
    ):
        if not isinstance(result, dict):
            continue

        text = (result.get("text") or "").strip()
        if not text:
            continue

        retrieved_rank = get_retrieved_rank(result, fallback_rank)

        context_units = extract_context_units_from_text(
            text=text,
            unresolved_text=unresolved_text,
            story_bible_evidence_text=story_bible_evidence_text,
            source_type="retrieved_topk",
            retrieved_rank=retrieved_rank,
            max_units=MAX_UNITS_PER_RETRIEVED_CHUNK,
        )

        best_context_score = max(
            [x["context_score"] for x in context_units],
            default=0,
        )

        new_result = {
            "rank": retrieved_rank,
            "chunk_id": result.get("chunk_id"),
            "raw_chunk_id": result.get("raw_chunk_id"),
            "normalized_chunk_id": result.get("normalized_chunk_id"),
            "chapter_index": result.get("chapter_index"),
            "chapter_title": result.get("chapter_title"),
            "section": result.get("section"),
            "paragraph_index": result.get("paragraph_index"),
            "text": text,

            "context_units": context_units,
            "best_context_score": best_context_score,

            "retrieval_sources": result.get("retrieval_sources", []),
            "candidate_origin": result.get("candidate_origin"),
            "score_final": result.get("score_final"),

            "kg_rag_origin": {
                "retrieval_sources": result.get("retrieval_sources", []),
                "candidate_origin": result.get("candidate_origin"),
                "merge_priority": result.get("merge_priority"),
                "vector_rank": result.get("vector_rank"),
                "kg_rank": result.get("kg_rank"),
                "kg_score": result.get("kg_score"),
                "kg_lexical_overlap": result.get("kg_lexical_overlap"),
                "kg_match_reasons": result.get("kg_match_reasons", []),
            },
        }

        new_results.append(new_result)

    new_results.sort(
        key=lambda x: (
            x.get("best_context_score", 0),
            x.get("score_final", 0.0) or 0.0,
        ),
        reverse=True,
    )

    return new_results


# =========================
# Selected context units
# =========================

def build_selected_context_units(
    story_bible_context_units: List[Dict[str, Any]],
    retrieved_context_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []

    # 1. Always keep Story Bible evidence as high-priority context.
    #    Story Bible evidence is the original source of unresolved mention,
    #    so it should not be filtered too strictly.
    for unit in story_bible_context_units:
        text = (unit.get("text") or "").strip()
        if not text:
            continue

        candidates.append({
            "source_priority": 4,
            **unit,
        })

    # 2. Add useful context units from retrieved_topk.
    for result in retrieved_context_results:
        rank = result.get("rank", 999)

        if isinstance(rank, str) and rank.isdigit():
            rank = int(rank)

        if not isinstance(rank, int):
            rank = 999

        # Give higher priority to top retrieved chunks.
        if rank == 1:
            source_priority = 3
        elif rank <= 3:
            source_priority = 2
        else:
            source_priority = 1

        for unit in result.get("context_units", []):
            text = (unit.get("text") or "").strip()
            if not text:
                continue

            context_score = int(unit.get("context_score", 0) or 0)
            context_labels = unit.get("context_labels", [])
            match_words = unit.get("match_words", [])

            if not isinstance(context_labels, list):
                context_labels = []

            if not isinstance(match_words, list):
                match_words = []

            # Filter 1:
            # Remove clearly weak / noisy units.
            # These are the context_score = 0 sentences that appeared in the current result.
            if context_score <= 0:
                continue

            # Filter 2:
            # If a unit has only ranking labels such as top1/top3,
            # but no actual match word or context hint, it may be weak.
            rank_only_labels = {
                "top1_retrieved_chunk",
                "top3_retrieved_chunk",
            }

            non_rank_labels = [
                label for label in context_labels
                if label not in rank_only_labels
            ]

            # Keep rank-only units only when they come from top1 chunk.
            # This preserves useful surrounding sentences from the most relevant chunk,
            # but removes weak sentences from rank 2 or lower.
            if not match_words and not non_rank_labels and rank != 1:
                continue

            candidates.append({
                "source_priority": source_priority,
                "source_type": "retrieved_topk",
                "source_rank": rank,
                "chunk_id": result.get("chunk_id"),
                "chapter_title": result.get("chapter_title"),
                "section": result.get("section"),
                "text": text,
                "context_score": context_score,
                "context_labels": context_labels,
                "match_words": match_words,
                "retrieval_sources": result.get("retrieval_sources", []),
                "candidate_origin": result.get("candidate_origin"),
            })

    # 3. Sort by source priority and context strength.
    candidates.sort(
        key=lambda x: (
            x.get("source_priority", 0),
            x.get("context_score", 0),
            len(x.get("match_words", [])),
            -int(x.get("source_rank", 999) or 999),
        ),
        reverse=True,
    )

    # 4. Deduplicate and limit selected context units.
    selected: List[Dict[str, Any]] = []
    seen = set()

    for cand in candidates:
        text = (cand.get("text") or "").strip()
        if not text:
            continue

        norm = normalize_for_match(text)
        if norm in seen:
            continue

        out = dict(cand)
        out.pop("source_priority", None)

        selected.append(out)
        seen.add(norm)

        if len(selected) >= MAX_SELECTED_CONTEXT_UNITS:
            break

    return selected


# =========================
# Build output
# =========================

def build_retrieval_status(data: Dict[str, Any]) -> Dict[str, Any]:
    stats = data.get("kg_rag_stats", {})
    if not isinstance(stats, dict):
        stats = {}

    vector_candidates = data.get("vector_candidates", [])
    retrieved_topk = data.get("retrieved_topk", [])

    return {
        "has_vector_hit": len(vector_candidates) > 0 or len(retrieved_topk) > 0,
        "has_kg_hit": int(stats.get("kg_matched_nodes", 0) or 0) > 0,
        "kg_matched_nodes": stats.get("kg_matched_nodes", 0),
        "kg_neighbor_edges": stats.get("kg_neighbor_edges", 0),
        "kg_related_chunks": stats.get("kg_related_chunks", 0),
        "both_vector_and_kg_hits": stats.get("both_vector_and_kg_hits", 0),
        "merged_candidates": stats.get("merged_candidates", 0),
    }


def build_output(data: Dict[str, Any], source_file_name: str) -> Dict[str, Any]:
    unresolved_id = data.get("unresolved_id") or data.get("item_id")
    unresolved_text = (data.get("unresolved_text") or "").strip()

    story_bible_evidence = data.get("story_bible_evidence", [])
    if not isinstance(story_bible_evidence, list):
        story_bible_evidence = []

    story_bible_evidence_text = (
        data.get("story_bible_evidence_text")
        or ""
    ).strip()

    if not story_bible_evidence_text:
        texts = []
        for ev in story_bible_evidence:
            if isinstance(ev, dict) and ev.get("text"):
                texts.append(ev.get("text"))
        story_bible_evidence_text = " ".join(texts).strip()

    retrieved_topk = data.get("retrieved_topk", [])
    if not isinstance(retrieved_topk, list):
        retrieved_topk = []

    story_bible_context_units = build_story_bible_context_units(
        story_bible_evidence=story_bible_evidence,
        unresolved_text=unresolved_text,
        story_bible_evidence_text=story_bible_evidence_text,
    )

    retrieved_context_results = build_retrieved_context_results(
        retrieved_topk=retrieved_topk,
        unresolved_text=unresolved_text,
        story_bible_evidence_text=story_bible_evidence_text,
    )

    selected_context_units = build_selected_context_units(
        story_bible_context_units=story_bible_context_units,
        retrieved_context_results=retrieved_context_results,
    )

    retrieval_status = build_retrieval_status(data)

    status = "success" if selected_context_units else "empty"

    return {
        "phase": "phase2-unresolved-1-2-extract",
        "source_stage": "phase2-unresolved-1-1-retrieve",

        "unresolved_id": unresolved_id,
        "unresolved_text": unresolved_text,

        "source_retrieve_file": source_file_name,
        "retrieval_method": data.get("retrieval_method"),
        "query_text": data.get("query_text"),
        "query_info": data.get("query_info"),

        "story_bible_evidence": story_bible_evidence,
        "story_bible_evidence_text": story_bible_evidence_text,
        "story_bible_context_units": story_bible_context_units,

        "retrieved_context_results": retrieved_context_results,
        "selected_context_units": selected_context_units,

        "retrieval_status": retrieval_status,

        "extract_note": {
            "purpose": (
                "Extract useful context units for Phase3 prose generation. "
                "This step does not judge whether the unresolved mention is solved."
            ),
            "main_inputs": [
                "story_bible_evidence",
                "retrieved_topk",
            ],
            "not_claim_verification": True,
        },

        "counts": {
            "story_bible_context_units": len(story_bible_context_units),
            "retrieved_context_results": len(retrieved_context_results),
            "selected_context_units": len(selected_context_units),
        },

        "status": status,
    }


# =========================
# File processing
# =========================

def unresolved_id_from_retrieve_file(path: Path) -> str:
    prefix = "phase2_unresolved_retrieve_"
    suffix = ".json"
    name = path.name

    if not name.startswith(prefix) or not name.endswith(suffix):
        raise ValueError(f"Invalid unresolved retrieve file name: {name}")

    return name[len(prefix):-len(suffix)]


def process_one_file(input_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    data = load_json(input_path)

    if not isinstance(data, dict):
        raise ValueError("Top-level JSON must be dict")

    unresolved_id = (
        data.get("unresolved_id")
        or data.get("item_id")
        or unresolved_id_from_retrieve_file(input_path)
    )

    out = build_output(data, input_path.name)

    output_path = EXTRACT_OUTPUT_DIR / f"phase2_unresolved_extract_{unresolved_id}.json"
    save_json(output_path, out)

    manifest_row = {
        "unresolved_id": unresolved_id,
        "unresolved_text": data.get("unresolved_text"),
        "status": out.get("status", "unknown"),
        "source_file": input_path.name,
        "output_file": output_path.name,
        "story_bible_context_units": out.get("counts", {}).get("story_bible_context_units", 0),
        "retrieved_context_results": out.get("counts", {}).get("retrieved_context_results", 0),
        "selected_context_units": out.get("counts", {}).get("selected_context_units", 0),
        "has_vector_hit": out.get("retrieval_status", {}).get("has_vector_hit", False),
        "has_kg_hit": out.get("retrieval_status", {}).get("has_kg_hit", False),
    }

    return manifest_row, out


def build_manifest_summary(manifest_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(manifest_items)
    success = sum(1 for x in manifest_items if x.get("status") == "success")
    empty = sum(1 for x in manifest_items if x.get("status") == "empty")
    failed = sum(1 for x in manifest_items if x.get("status") == "fail")

    kg_hit = sum(1 for x in manifest_items if x.get("has_kg_hit") is True)
    vector_hit = sum(1 for x in manifest_items if x.get("has_vector_hit") is True)

    selected_total = sum(
        int(x.get("selected_context_units", 0) or 0)
        for x in manifest_items
        if x.get("status") != "fail"
    )

    avg_selected = selected_total / success if success > 0 else 0.0

    return {
        "num_files": total,
        "success": success,
        "empty": empty,
        "failed": failed,
        "vector_hit_items": vector_hit,
        "kg_hit_items": kg_hit,
        "avg_selected_context_units": avg_selected,
    }


# =========================
# Main
# =========================

def main() -> None:
    input_files = sorted(
        RETRIEVE_OUTPUT_DIR.glob("phase2_unresolved_retrieve_unresolved_*.json")
    )

    if not input_files:
        print(f"[INFO] no unresolved retrieve files: {RETRIEVE_OUTPUT_DIR}")
        return

    manifest_items: List[Dict[str, Any]] = []
    combined_results: List[Dict[str, Any]] = []

    print("[START] phase2 unresolved extract")
    print(f"input_dir : {RETRIEVE_OUTPUT_DIR}")
    print(f"output_dir: {EXTRACT_OUTPUT_DIR}")
    print(f"log_dir   : {LOG_DIR}")
    print(f"num_files : {len(input_files)}")

    for input_path in input_files:
        try:
            manifest_row, out = process_one_file(input_path)

            print(
                f"[OK] {input_path.name} -> "
                f"{manifest_row['output_file']} ({manifest_row['status']})"
            )

            manifest_items.append(manifest_row)
            combined_results.append(out)

        except Exception as e:
            print(f"[FAIL] {input_path.name}: {e}")

            manifest_items.append({
                "unresolved_id": input_path.name,
                "status": "fail",
                "source_file": input_path.name,
                "error": str(e),
            })

    summary = build_manifest_summary(manifest_items)

    manifest_obj = {
        "summary": summary,
        "items": manifest_items,
    }

    save_json(MANIFEST_PATH, manifest_obj)
    save_json(SUMMARY_PATH, summary)

    combined_obj = {
        "phase": "phase2-unresolved-1-2-extract",
        "count": len(combined_results),
        "results": combined_results,
    }

    save_json(COMBINED_OUTPUT_PATH, combined_obj)

    print("[DONE] phase2 unresolved extract finished")
    print(f"success: {summary['success']}")
    print(f"empty  : {summary['empty']}")
    print(f"failed : {summary['failed']}")
    print(f"vector_hit_items: {summary['vector_hit_items']}")
    print(f"kg_hit_items    : {summary['kg_hit_items']}")
    print(f"avg_selected_context_units: {summary['avg_selected_context_units']:.2f}")
    print(f"manifest: {MANIFEST_PATH}")
    print(f"summary : {SUMMARY_PATH}")
    print(f"combined: {COMBINED_OUTPUT_PATH}")


if __name__ == "__main__":
    main()