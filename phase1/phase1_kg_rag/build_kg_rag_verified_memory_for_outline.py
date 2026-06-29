import json
from pathlib import Path
from typing import Any, Dict, List


BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "outputs_memory"

CORE_MEMORY_PATH = INPUT_DIR / "phase1_kg_rag_core_memory_supported.json"
CANDIDATE_MEMORY_PATH = INPUT_DIR / "phase1_kg_rag_candidate_memory_partially_supported.json"
EXCLUDED_MEMORY_PATH = INPUT_DIR / "phase1_kg_rag_excluded_memory_unsupported.json"

OUTPUT_DIR = BASE_DIR / "outputs_evidence_based_memory"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTLINE_MEMORY_PATH = OUTPUT_DIR / "phase1_kg_rag_evidence_based_memory_for_outline.json"
MEMORY_BY_TYPE_PATH = OUTPUT_DIR / "phase1_kg_rag_evidence_based_memory_by_type.json"
SUMMARY_PATH = OUTPUT_DIR / "phase1_kg_rag_evidence_based_memory_summary.json"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def load_memory_items(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"memory file not found: {path}")

    data = load_json(path)

    if not isinstance(data, dict):
        raise ValueError(f"memory file top-level must be dict: {path}")

    items = data.get("items", [])

    if not isinstance(items, list):
        raise ValueError(f"memory file must contain list field 'items': {path}")

    return [x for x in items if isinstance(x, dict)]


def judgement_to_outline_usage(memory_strength: str) -> str:
    if memory_strength == "strong":
        return "must_use_as_consistency_constraint"
    if memory_strength == "weak":
        return "may_use_as_reference_with_caution"
    return "do_not_use"


def confidence_to_int(value: Any) -> int:
    try:
        v = int(value)
    except Exception:
        v = 1

    return max(1, min(5, v))


def build_memory_text(record: Dict[str, Any]) -> str:
    memory_text = (record.get("memory_text") or "").strip()
    claim_text = (record.get("claim_text") or "").strip()

    if memory_text:
        return memory_text

    if claim_text:
        return claim_text

    subject = (record.get("subject") or "").strip()
    predicate = (record.get("predicate") or "").strip()
    obj = (record.get("object") or "").strip()

    return " ".join([x for x in [subject, predicate, obj] if x]).strip()


def build_evidence_summary(record: Dict[str, Any]) -> str:
    summary = (record.get("evidence_summary") or "").strip()
    if summary:
        return summary

    texts = safe_list(record.get("selected_evidence_texts", []))
    texts = [str(x).strip() for x in texts if str(x).strip()]

    return " / ".join(texts)


def build_outline_memory_record(
    record: Dict[str, Any],
    memory_strength: str,
    index: int,
) -> Dict[str, Any]:
    source_memory_id = record.get("memory_id", "")
    source_item_id = record.get("source_item_id", "")

    outline_memory_id = f"kg_rag_outline_mem_{index:04d}"

    confidence = confidence_to_int(record.get("claim_confidence", 1))

    return {
        "memory_id": outline_memory_id,
        "source_memory_id": source_memory_id,
        "source_item_id": source_item_id,

        "source_stage": "phase1-kg-rag-evidence-based-memory-for-outline",
        "retrieval_method": record.get("retrieval_method", ""),

        "item_type": record.get("item_type", ""),
        "subtype": record.get("subtype", ""),
        "verification_focus": record.get("verification_focus", ""),

        "memory_strength": memory_strength,
        "confidence": confidence,
        "memory_policy": record.get("memory_policy", ""),
        "usage_policy": record.get("usage_policy", ""),
        "outline_usage": judgement_to_outline_usage(memory_strength),

        "memory_text": build_memory_text(record),
        "evidence_summary": build_evidence_summary(record),

        "claim_text": record.get("claim_text", ""),
        "subject": record.get("subject", ""),
        "predicate": record.get("predicate", ""),
        "object": record.get("object", ""),

        "final_judgement": record.get("final_judgement", ""),
        "final_reasoning": record.get("final_reasoning", ""),
        "selection_summary": record.get("selection_summary", ""),

        "selected_evidence_texts": safe_list(record.get("selected_evidence_texts", [])),
        "selected_evidence": safe_list(record.get("selected_evidence", [])),

        "support_labels_used": safe_list(record.get("support_labels_used", [])),
        "retrieval_origins_used": safe_list(record.get("retrieval_origins_used", [])),

        "num_support_candidates": record.get("num_support_candidates", 0),
        "num_selected_evidence": record.get("num_selected_evidence", 0),
        "num_direct_support_evidence": record.get("num_direct_support_evidence", 0),
        "num_vector_plus_kg_evidence": record.get("num_vector_plus_kg_evidence", 0),

        "review_required": record.get("review_required", False),
        "status": record.get("status", "unknown"),
        "source_file": record.get("source_file", ""),
    }


def init_type_bucket() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "character": [],
        "organization": [],
        "term": [],
        "relation": [],
        "event": [],
        "unresolved": [],
        "world_constraint": [],
        "other": [],
    }


def init_type_counter() -> Dict[str, Dict[str, int]]:
    return {
        "character": {"total": 0, "strong": 0, "weak": 0},
        "organization": {"total": 0, "strong": 0, "weak": 0},
        "term": {"total": 0, "strong": 0, "weak": 0},
        "relation": {"total": 0, "strong": 0, "weak": 0},
        "event": {"total": 0, "strong": 0, "weak": 0},
        "unresolved": {"total": 0, "strong": 0, "weak": 0},
        "world_constraint": {"total": 0, "strong": 0, "weak": 0},
        "other": {"total": 0, "strong": 0, "weak": 0},
    }


def add_to_type_structures(
    memory_by_type: Dict[str, List[Dict[str, Any]]],
    type_counter: Dict[str, Dict[str, int]],
    record: Dict[str, Any],
) -> None:
    item_type = record.get("item_type", "")
    memory_strength = record.get("memory_strength", "")

    key = item_type if item_type in memory_by_type else "other"

    memory_by_type[key].append(record)

    type_counter[key]["total"] += 1

    if memory_strength in {"strong", "weak"}:
        type_counter[key][memory_strength] += 1


def count_origin(memory_records: List[Dict[str, Any]]) -> Dict[str, int]:
    counter: Dict[str, int] = {}

    for record in memory_records:
        for origin in safe_list(record.get("retrieval_origins_used", [])):
            origin = str(origin).strip()
            if not origin:
                continue
            counter[origin] = counter.get(origin, 0) + 1

    return counter


def build_summary(
    outline_memory: List[Dict[str, Any]],
    core_count: int,
    candidate_count: int,
    excluded_count: int,
    type_counter: Dict[str, Dict[str, int]],
) -> Dict[str, Any]:
    review_required_count = sum(
        1 for x in outline_memory
        if x.get("review_required") is True
    )

    vector_plus_kg_memory_count = sum(
        1 for x in outline_memory
        if x.get("num_vector_plus_kg_evidence", 0) > 0
    )

    return {
        "phase": "phase1-kg-rag-evidence-based-memory-summary",
        "source_stage": "phase1-kg-rag-verified-memory-set",

        "input_core_memory_supported": core_count,
        "input_candidate_memory_partially_supported": candidate_count,
        "input_excluded_memory_unsupported": excluded_count,

        "total_outline_memory": len(outline_memory),
        "strong_memory": sum(1 for x in outline_memory if x.get("memory_strength") == "strong"),
        "weak_memory": sum(1 for x in outline_memory if x.get("memory_strength") == "weak"),

        "excluded_memory_not_used_for_outline": excluded_count,

        "review_required_memory": review_required_count,
        "vector_plus_kg_memory_count": vector_plus_kg_memory_count,

        "retrieval_origin_counter": count_origin(outline_memory),
        "item_type_breakdown": type_counter,
    }


def main() -> None:
    core_items = load_memory_items(CORE_MEMORY_PATH)
    candidate_items = load_memory_items(CANDIDATE_MEMORY_PATH)
    excluded_items = load_memory_items(EXCLUDED_MEMORY_PATH)

    outline_memory: List[Dict[str, Any]] = []

    index = 1

    for record in core_items:
        outline_memory.append(
            build_outline_memory_record(
                record=record,
                memory_strength="strong",
                index=index,
            )
        )
        index += 1

    for record in candidate_items:
        outline_memory.append(
            build_outline_memory_record(
                record=record,
                memory_strength="weak",
                index=index,
            )
        )
        index += 1

    outline_memory.sort(
        key=lambda x: (
            x.get("item_type", ""),
            x.get("source_item_id", ""),
            x.get("memory_strength", ""),
        )
    )

    memory_by_type = init_type_bucket()
    type_counter = init_type_counter()

    for record in outline_memory:
        add_to_type_structures(
            memory_by_type=memory_by_type,
            type_counter=type_counter,
            record=record,
        )

    summary = build_summary(
        outline_memory=outline_memory,
        core_count=len(core_items),
        candidate_count=len(candidate_items),
        excluded_count=len(excluded_items),
        type_counter=type_counter,
    )

    full_output = {
        "phase": "phase1-kg-rag-evidence-based-memory-for-outline",
        "source_stage": "phase1-kg-rag-verified-memory-set",
        "description": (
            "Evidence-based outline memory constructed from KG-RAG verified memory. "
            "Strong memory is derived from supported items. Weak memory is derived from "
            "partially_supported items. Unsupported items are excluded from outline input."
        ),
        "summary": summary,
        "memory": outline_memory,
    }

    by_type_output = {
        "phase": "phase1-kg-rag-evidence-based-memory-by-type",
        "source_stage": "phase1-kg-rag-verified-memory-set",
        "summary": summary,
        "memory_by_type": memory_by_type,
    }

    save_json(OUTLINE_MEMORY_PATH, full_output)
    save_json(MEMORY_BY_TYPE_PATH, by_type_output)
    save_json(SUMMARY_PATH, summary)

    print("[DONE] KG-RAG evidence-based memory for outline build finished")
    print(f"core input      : {CORE_MEMORY_PATH}")
    print(f"candidate input : {CANDIDATE_MEMORY_PATH}")
    print(f"excluded input  : {EXCLUDED_MEMORY_PATH}")
    print("-" * 80)
    print(f"output outline  : {OUTLINE_MEMORY_PATH}")
    print(f"output by type  : {MEMORY_BY_TYPE_PATH}")
    print(f"output summary  : {SUMMARY_PATH}")
    print("-" * 80)
    print(f"total_outline_memory             : {summary['total_outline_memory']}")
    print(f"strong_memory                    : {summary['strong_memory']}")
    print(f"weak_memory                      : {summary['weak_memory']}")
    print(f"excluded_memory_not_used_for_outline: {summary['excluded_memory_not_used_for_outline']}")
    print(f"review_required_memory           : {summary['review_required_memory']}")
    print(f"vector_plus_kg_memory_count      : {summary['vector_plus_kg_memory_count']}")


if __name__ == "__main__":
    main()