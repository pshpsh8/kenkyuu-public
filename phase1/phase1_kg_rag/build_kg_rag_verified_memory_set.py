import json
from pathlib import Path
from typing import Any, Dict, List


BASE_DIR = Path(__file__).resolve().parent

VERIFIED_ITEMS_PATH = (
    BASE_DIR
    / "outputs"
    / "select"
    / "phase1_kg_rag_verified_items.json"
)

OUTPUT_DIR = BASE_DIR / "outputs_memory"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FULL_MEMORY_SET_PATH = OUTPUT_DIR / "phase1_kg_rag_verified_memory_set.json"
SUMMARY_PATH = OUTPUT_DIR / "phase1_kg_rag_verified_memory_set_summary.json"

CORE_MEMORY_PATH = OUTPUT_DIR / "phase1_kg_rag_core_memory_supported.json"
CANDIDATE_MEMORY_PATH = OUTPUT_DIR / "phase1_kg_rag_candidate_memory_partially_supported.json"
EXCLUDED_MEMORY_PATH = OUTPUT_DIR / "phase1_kg_rag_excluded_memory_unsupported.json"
REVIEW_REQUIRED_MEMORY_PATH = OUTPUT_DIR / "phase1_kg_rag_review_required_memory.json"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def judgement_to_memory_strength(judgement: str) -> str:
    if judgement == "supported":
        return "strong"
    if judgement == "partially_supported":
        return "weak"
    return "excluded"


def judgement_to_memory_policy(judgement: str) -> str:
    if judgement == "supported":
        return "hard_constraint"
    if judgement == "partially_supported":
        return "soft_reference"
    return "excluded"


def judgement_to_usage_policy(judgement: str) -> str:
    if judgement == "supported":
        return "use_as_core_memory"
    if judgement == "partially_supported":
        return "use_as_candidate_memory_with_caution"
    return "do_not_use_for_generation"


def should_require_review(item: Dict[str, Any]) -> bool:
    judgement = item.get("final_judgement", "")
    item_type = item.get("item_type", "")
    confidence = item.get("claim_confidence", 1)
    num_selected_evidence = item.get("num_selected_evidence", 0)
    num_direct_support = item.get("num_direct_support_evidence", 0)

    try:
        confidence = int(confidence)
    except Exception:
        confidence = 1

    if judgement == "unsupported":
        return True

    if judgement == "partially_supported":
        return True

    if item_type in {"event", "relation", "unresolved"}:
        return True

    if confidence <= 2:
        return True

    if num_selected_evidence == 0:
        return True

    if num_direct_support == 0 and item_type in {"event", "relation", "world_constraint"}:
        return True

    return False


def build_memory_text(item: Dict[str, Any]) -> str:
    claim_text = (item.get("claim_text") or "").strip()
    subject = (item.get("subject") or "").strip()
    predicate = (item.get("predicate") or "").strip()
    obj = (item.get("object") or "").strip()

    if claim_text:
        return claim_text

    parts = [x for x in [subject, predicate, obj] if x]
    return " ".join(parts).strip()


def build_evidence_summary(item: Dict[str, Any]) -> str:
    evidence_texts = safe_list(item.get("selected_evidence_texts", []))

    if not evidence_texts:
        return ""

    return " / ".join(str(x).strip() for x in evidence_texts if str(x).strip())


def build_memory_record(item: Dict[str, Any], index: int) -> Dict[str, Any]:
    judgement = item.get("final_judgement", "unsupported")
    selected_evidence = safe_list(item.get("selected_evidence", []))

    memory_id = f"kg_rag_mem_{index:04d}"

    return {
        "memory_id": memory_id,

        "source_item_id": item.get("item_id", ""),
        "source_stage": "phase1-kg-rag-verified-items",
        "retrieval_method": item.get("retrieval_method", ""),

        "item_type": item.get("item_type", ""),
        "subtype": item.get("subtype", ""),
        "verification_focus": item.get("verification_focus", ""),

        "memory_text": build_memory_text(item),
        "claim_text": item.get("claim_text", ""),
        "subject": item.get("subject", ""),
        "predicate": item.get("predicate", ""),
        "object": item.get("object", ""),

        "final_judgement": judgement,
        "claim_confidence": item.get("claim_confidence", 1),

        "memory_strength": judgement_to_memory_strength(judgement),
        "memory_policy": judgement_to_memory_policy(judgement),
        "usage_policy": judgement_to_usage_policy(judgement),
        "review_required": should_require_review(item),

        "num_support_candidates": item.get("num_support_candidates", 0),
        "num_selected_evidence": item.get("num_selected_evidence", 0),
        "num_direct_support_evidence": item.get("num_direct_support_evidence", 0),
        "num_vector_plus_kg_evidence": item.get("num_vector_plus_kg_evidence", 0),

        "selected_evidence_texts": safe_list(item.get("selected_evidence_texts", [])),
        "evidence_summary": build_evidence_summary(item),
        "selected_evidence": selected_evidence,

        "support_labels_used": safe_list(item.get("support_labels_used", [])),
        "retrieval_origins_used": safe_list(item.get("retrieval_origins_used", [])),

        "selection_summary": item.get("selection_summary", ""),
        "final_reasoning": item.get("final_reasoning", ""),

        "status": item.get("status", "unknown"),
        "source_file": item.get("source_file", ""),
    }


def init_item_type_counter() -> Dict[str, Dict[str, int]]:
    return {
        "character": {"total": 0, "strong": 0, "weak": 0, "excluded": 0},
        "organization": {"total": 0, "strong": 0, "weak": 0, "excluded": 0},
        "term": {"total": 0, "strong": 0, "weak": 0, "excluded": 0},
        "relation": {"total": 0, "strong": 0, "weak": 0, "excluded": 0},
        "event": {"total": 0, "strong": 0, "weak": 0, "excluded": 0},
        "unresolved": {"total": 0, "strong": 0, "weak": 0, "excluded": 0},
        "world_constraint": {"total": 0, "strong": 0, "weak": 0, "excluded": 0},
        "other": {"total": 0, "strong": 0, "weak": 0, "excluded": 0},
    }


def update_item_type_counter(
    counter: Dict[str, Dict[str, int]],
    item_type: str,
    memory_strength: str,
) -> None:
    key = item_type if item_type in counter else "other"

    counter[key]["total"] += 1

    if memory_strength in {"strong", "weak", "excluded"}:
        counter[key][memory_strength] += 1
    else:
        counter[key]["excluded"] += 1


def build_summary(memory_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(memory_records)

    strong = [x for x in memory_records if x.get("memory_strength") == "strong"]
    weak = [x for x in memory_records if x.get("memory_strength") == "weak"]
    excluded = [x for x in memory_records if x.get("memory_strength") == "excluded"]
    review_required = [x for x in memory_records if x.get("review_required") is True]

    item_type_counter = init_item_type_counter()

    origin_counter: Dict[str, int] = {}
    policy_counter: Dict[str, int] = {}

    for record in memory_records:
        update_item_type_counter(
            counter=item_type_counter,
            item_type=record.get("item_type", ""),
            memory_strength=record.get("memory_strength", "excluded"),
        )

        policy = record.get("memory_policy", "unknown")
        policy_counter[policy] = policy_counter.get(policy, 0) + 1

        for origin in safe_list(record.get("retrieval_origins_used", [])):
            origin = str(origin)
            origin_counter[origin] = origin_counter.get(origin, 0) + 1

    return {
        "phase": "phase1-kg-rag-verified-memory-set-summary",
        "source_stage": "phase1-kg-rag-verified-items",

        "total_memory_records": total,

        "strong_memory_supported": len(strong),
        "weak_memory_partially_supported": len(weak),
        "excluded_memory_unsupported": len(excluded),

        "phase2_usable_memory": len(strong) + len(weak),
        "review_required_memory": len(review_required),

        "memory_policy_counter": policy_counter,
        "retrieval_origin_counter": origin_counter,
        "item_type_breakdown": item_type_counter,
    }


def main() -> None:
    if not VERIFIED_ITEMS_PATH.exists():
        raise FileNotFoundError(f"verified items not found: {VERIFIED_ITEMS_PATH}")

    data = load_json(VERIFIED_ITEMS_PATH)

    if not isinstance(data, dict):
        raise ValueError("verified items json top-level must be dict")

    items = data.get("items", [])

    if not isinstance(items, list):
        raise ValueError("verified items json must contain list field: items")

    memory_records: List[Dict[str, Any]] = []

    for i, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue

        memory_records.append(build_memory_record(item, i))

    strong_memory = [
        x for x in memory_records
        if x.get("memory_strength") == "strong"
    ]

    weak_memory = [
        x for x in memory_records
        if x.get("memory_strength") == "weak"
    ]

    excluded_memory = [
        x for x in memory_records
        if x.get("memory_strength") == "excluded"
    ]

    review_required_memory = [
        x for x in memory_records
        if x.get("review_required") is True
    ]

    summary = build_summary(memory_records)

    full_output = {
        "phase": "phase1-kg-rag-verified-memory-set",
        "source_stage": "phase1-kg-rag-verified-items",
        "input_path": str(VERIFIED_ITEMS_PATH),

        "summary": summary,

        "memory_records": memory_records,
    }

    save_json(FULL_MEMORY_SET_PATH, full_output)
    save_json(SUMMARY_PATH, summary)

    save_json(CORE_MEMORY_PATH, {
        "phase": "phase1-kg-rag-core-memory-supported",
        "source_stage": "phase1-kg-rag-verified-memory-set",
        "count": len(strong_memory),
        "items": strong_memory,
    })

    save_json(CANDIDATE_MEMORY_PATH, {
        "phase": "phase1-kg-rag-candidate-memory-partially-supported",
        "source_stage": "phase1-kg-rag-verified-memory-set",
        "count": len(weak_memory),
        "items": weak_memory,
    })

    save_json(EXCLUDED_MEMORY_PATH, {
        "phase": "phase1-kg-rag-excluded-memory-unsupported",
        "source_stage": "phase1-kg-rag-verified-memory-set",
        "count": len(excluded_memory),
        "items": excluded_memory,
    })

    save_json(REVIEW_REQUIRED_MEMORY_PATH, {
        "phase": "phase1-kg-rag-review-required-memory",
        "source_stage": "phase1-kg-rag-verified-memory-set",
        "count": len(review_required_memory),
        "items": review_required_memory,
    })

    print("[DONE] KG-RAG verified memory set build finished")
    print(f"input     : {VERIFIED_ITEMS_PATH}")
    print(f"output    : {FULL_MEMORY_SET_PATH}")
    print(f"summary   : {SUMMARY_PATH}")
    print("-" * 80)
    print(f"total_memory_records          : {summary['total_memory_records']}")
    print(f"strong_memory_supported       : {summary['strong_memory_supported']}")
    print(f"weak_memory_partially_supported: {summary['weak_memory_partially_supported']}")
    print(f"excluded_memory_unsupported   : {summary['excluded_memory_unsupported']}")
    print(f"phase2_usable_memory          : {summary['phase2_usable_memory']}")
    print(f"review_required_memory        : {summary['review_required_memory']}")


if __name__ == "__main__":
    main()