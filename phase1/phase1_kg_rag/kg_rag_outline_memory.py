import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = (
    BASE_DIR
    / "outputs_evidence_based_memory"
    / "phase1_kg_rag_evidence_based_memory_for_outline.json"
)

OUTPUT_DIR = BASE_DIR / "phase2_inputs_kg_rag"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_OUTPUT_PATH = OUTPUT_DIR / "phase1_kg_rag_outline_memory_required.json"
NON_REQUIRED_OUTPUT_PATH = OUTPUT_DIR / "phase1_kg_rag_outline_memory_non_required.json"
SUMMARY_OUTPUT_PATH = OUTPUT_DIR / "phase1_kg_rag_outline_memory_field_split_summary.json"


REQUIRED_FIELDS = [
    "memory_id",
    "item_type",
    "memory_strength",
    "outline_usage",
    "memory_text",
    "selected_evidence_texts",
    "evidence_chunks",
]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def sort_key(record: Dict[str, Any]) -> Tuple[str, str, int, str]:
    strength_order = {
        "strong": 0,
        "weak": 1,
    }

    return (
        str(record.get("item_type", "")),
        str(record.get("source_item_id", "")),
        strength_order.get(str(record.get("memory_strength", "")), 9),
        str(record.get("memory_id", "")),
    )


def build_new_memory_id(index: int) -> str:
    return f"kg_rag_outline_mem_{index:04d}"


def build_selected_evidence_texts(record: Dict[str, Any]) -> List[str]:
    texts = safe_list(record.get("selected_evidence_texts", []))
    out: List[str] = []
    seen = set()

    for text in texts:
        text = str(text).strip()
        if text and text not in seen:
            out.append(text)
            seen.add(text)

    if out:
        return out

    selected_evidence = safe_list(record.get("selected_evidence", []))

    for ev in selected_evidence:
        if not isinstance(ev, dict):
            continue

        text = str(ev.get("text") or "").strip()
        if text and text not in seen:
            out.append(text)
            seen.add(text)

    return out


def build_compact_evidence_chunks(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    selected_evidence = safe_list(record.get("selected_evidence", []))

    chunks: List[Dict[str, Any]] = []
    seen = set()

    for ev in selected_evidence:
        if not isinstance(ev, dict):
            continue

        text = (ev.get("text") or "").strip()
        source_paragraph = (ev.get("source_paragraph") or "").strip()

        if not text:
            continue

        key = (text, source_paragraph)
        if key in seen:
            continue

        seen.add(key)

        chunks.append({
            "text": text,
            "source_paragraph": source_paragraph,
        })

    return chunks


def split_record_fields(
    record: Dict[str, Any],
    new_memory_id: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    original_memory_id = record.get("memory_id")

    required_part: Dict[str, Any] = {
        "memory_id": new_memory_id,
        "item_type": record.get("item_type"),
        "memory_strength": record.get("memory_strength"),
        "outline_usage": record.get("outline_usage"),
        "memory_text": record.get("memory_text"),
        "selected_evidence_texts": build_selected_evidence_texts(record),
        "evidence_chunks": build_compact_evidence_chunks(record),
    }

    non_required_part: Dict[str, Any] = {}

    for key, value in record.items():
        if key not in required_part:
            non_required_part[key] = value

    non_required_part["memory_id"] = new_memory_id
    non_required_part["original_outline_memory_id"] = original_memory_id
    non_required_part["item_type"] = record.get("item_type")
    non_required_part["memory_strength"] = record.get("memory_strength")

    return required_part, non_required_part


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


def update_type_counter(
    counter: Dict[str, Dict[str, int]],
    item_type: str,
    memory_strength: str,
) -> None:
    key = item_type if item_type in counter else "other"

    counter[key]["total"] += 1

    if memory_strength in {"strong", "weak"}:
        counter[key][memory_strength] += 1


def build_summary(required_memory: List[Dict[str, Any]]) -> Dict[str, Any]:
    type_counter = init_type_counter()

    strong = 0
    weak = 0

    records_without_selected_evidence_texts = 0
    records_without_evidence_chunks = 0
    evidence_chunk_count = 0

    for record in required_memory:
        memory_strength = record.get("memory_strength", "")
        item_type = record.get("item_type", "")

        if memory_strength == "strong":
            strong += 1
        elif memory_strength == "weak":
            weak += 1

        selected_evidence_texts = safe_list(record.get("selected_evidence_texts", []))
        evidence_chunks = safe_list(record.get("evidence_chunks", []))

        if not selected_evidence_texts:
            records_without_selected_evidence_texts += 1

        if not evidence_chunks:
            records_without_evidence_chunks += 1

        evidence_chunk_count += len(evidence_chunks)

        update_type_counter(
            counter=type_counter,
            item_type=item_type,
            memory_strength=memory_strength,
        )

    return {
        "phase": "phase1-kg-rag-outline-memory-field-split-summary",
        "source_stage": "phase1-kg-rag-evidence-based-memory-for-outline",
        "input_path": str(INPUT_PATH),

        "total_required_memory": len(required_memory),
        "strong_memory": strong,
        "weak_memory": weak,

        "records_without_selected_evidence_texts": records_without_selected_evidence_texts,
        "records_without_evidence_chunks": records_without_evidence_chunks,
        "total_evidence_chunks": evidence_chunk_count,

        "required_fields": REQUIRED_FIELDS,

        "note": (
            "Required memory keeps only prompt-ready fields for Phase2 outline generation. "
            "Evidence summary, confidence, source identifiers, retrieval method, full selected evidence, "
            "KG match reasons, and other trace/debug information are stored in the non-required file."
        ),

        "item_type_breakdown": type_counter,

        "output_required_path": str(REQUIRED_OUTPUT_PATH),
        "output_non_required_path": str(NON_REQUIRED_OUTPUT_PATH),
    }


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"input outline memory not found: {INPUT_PATH}")

    data = load_json(INPUT_PATH)

    if not isinstance(data, dict):
        raise ValueError("input json top-level must be dict")

    memory = data.get("memory", [])

    if not isinstance(memory, list):
        raise ValueError("input json must contain list field: memory")

    memory_records = [record for record in memory if isinstance(record, dict)]
    memory_records.sort(key=sort_key)

    required_memory: List[Dict[str, Any]] = []
    non_required_memory: List[Dict[str, Any]] = []

    for index, record in enumerate(memory_records, start=1):
        new_memory_id = build_new_memory_id(index)

        required_part, non_required_part = split_record_fields(
            record=record,
            new_memory_id=new_memory_id,
        )

        required_memory.append(required_part)
        non_required_memory.append(non_required_part)

    required_output = {
        "count": len(required_memory),
        "memory": required_memory,
    }

    non_required_output = {
        "phase": "phase1-kg-rag-outline-memory-non-required",
        "source_stage": "phase1-kg-rag-evidence-based-memory-for-outline",
        "description": (
            "Non-required fields separated from the prompt-ready memory. "
            "This file preserves confidence, evidence summary, source identifiers, "
            "reasoning, full selected evidence, retrieval traces, KG match reasons, "
            "and debug information."
        ),
        "count": len(non_required_memory),
        "memory": non_required_memory,
    }

    summary = build_summary(required_memory)

    save_json(REQUIRED_OUTPUT_PATH, required_output)
    save_json(NON_REQUIRED_OUTPUT_PATH, non_required_output)
    save_json(SUMMARY_OUTPUT_PATH, summary)

    print("[DONE] KG-RAG outline memory field split finished")
    print(f"input              : {INPUT_PATH}")
    print(f"required output    : {REQUIRED_OUTPUT_PATH}")
    print(f"non-required output: {NON_REQUIRED_OUTPUT_PATH}")
    print(f"summary output     : {SUMMARY_OUTPUT_PATH}")
    print("-" * 80)
    print(f"total_required_memory                 : {summary['total_required_memory']}")
    print(f"strong_memory                         : {summary['strong_memory']}")
    print(f"weak_memory                           : {summary['weak_memory']}")
    print(f"records_without_selected_evidence_texts: {summary['records_without_selected_evidence_texts']}")
    print(f"records_without_evidence_chunks       : {summary['records_without_evidence_chunks']}")
    print(f"total_evidence_chunks                 : {summary['total_evidence_chunks']}")


if __name__ == "__main__":
    main()