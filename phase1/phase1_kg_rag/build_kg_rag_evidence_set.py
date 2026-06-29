import json
from pathlib import Path
from typing import Any, Dict, List


BASE_DIR = Path(__file__).resolve().parent
SELECT_OUTPUT_DIR = BASE_DIR / "outputs" / "select"

OUTPUT_FILENAME = "phase1_kg_rag_verified_items.json"
SUMMARY_FILENAME = "phase1_kg_rag_verified_items_summary.json"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def extract_selected_evidence_texts(selected_evidence: List[Dict[str, Any]]) -> List[str]:
    texts = []

    for ev in selected_evidence:
        if not isinstance(ev, dict):
            continue

        text = (ev.get("text") or "").strip()
        if text:
            texts.append(text)

    return texts


def extract_support_labels_used(selected_evidence: List[Dict[str, Any]]) -> List[str]:
    out = []
    seen = set()

    for ev in selected_evidence:
        if not isinstance(ev, dict):
            continue

        labels = ev.get("support_labels", [])
        if not isinstance(labels, list):
            continue

        for label in labels:
            label = str(label).strip()
            if label and label not in seen:
                out.append(label)
                seen.add(label)

    return out


def count_direct_support(selected_evidence: List[Dict[str, Any]]) -> int:
    n = 0

    for ev in selected_evidence:
        if not isinstance(ev, dict):
            continue

        if bool(ev.get("direct_support", False)):
            n += 1

    return n


def count_vector_plus_kg_evidence(selected_evidence: List[Dict[str, Any]]) -> int:
    n = 0

    for ev in selected_evidence:
        if not isinstance(ev, dict):
            continue

        sources = ev.get("retrieval_sources", [])
        origin = ev.get("candidate_origin", "")

        if isinstance(sources, list) and "vector" in sources and "kg" in sources:
            n += 1
        elif origin == "vector_plus_kg":
            n += 1

    return n


def collect_retrieval_origins(selected_evidence: List[Dict[str, Any]]) -> List[str]:
    out = []
    seen = set()

    for ev in selected_evidence:
        if not isinstance(ev, dict):
            continue

        origin = ev.get("candidate_origin")
        if origin:
            origin = str(origin).strip()
            if origin and origin not in seen:
                out.append(origin)
                seen.add(origin)

        sources = ev.get("retrieval_sources", [])
        if isinstance(sources, list):
            key = "+".join(sorted([str(x) for x in sources if x]))
            if key and key not in seen:
                out.append(key)
                seen.add(key)

    return out


def build_item_summary(data: Dict[str, Any]) -> Dict[str, Any]:
    selected_evidence = safe_list(data.get("selected_evidence", []))

    return {
        "item_id": data.get("item_id", ""),
        "item_type": data.get("item_type", ""),
        "subtype": data.get("subtype", ""),
        "verification_focus": data.get("verification_focus", ""),

        "claim_text": data.get("claim_text", ""),
        "subject": data.get("subject", ""),
        "predicate": data.get("predicate", ""),
        "object": data.get("object", ""),

        "retrieval_method": data.get("retrieval_method", ""),
        "final_judgement": data.get("final_judgement", "unsupported"),
        "claim_confidence": data.get("claim_confidence", 1),
        "final_reasoning": data.get("final_reasoning", ""),
        "selection_summary": data.get("selection_summary", ""),

        "num_support_candidates": data.get("num_support_candidates", 0),
        "num_selected_evidence": len(selected_evidence),
        "num_direct_support_evidence": count_direct_support(selected_evidence),
        "num_vector_plus_kg_evidence": count_vector_plus_kg_evidence(selected_evidence),

        "selected_evidence_texts": extract_selected_evidence_texts(selected_evidence),
        "support_labels_used": extract_support_labels_used(selected_evidence),
        "retrieval_origins_used": collect_retrieval_origins(selected_evidence),

        "selected_evidence": selected_evidence,

        "status": data.get("status", "unknown"),
        "source_file": data.get("_source_file", ""),
    }


def init_type_counter() -> Dict[str, Dict[str, int]]:
    return {
        "character": {"total": 0, "supported": 0, "partially_supported": 0, "unsupported": 0},
        "organization": {"total": 0, "supported": 0, "partially_supported": 0, "unsupported": 0},
        "term": {"total": 0, "supported": 0, "partially_supported": 0, "unsupported": 0},
        "relation": {"total": 0, "supported": 0, "partially_supported": 0, "unsupported": 0},
        "event": {"total": 0, "supported": 0, "partially_supported": 0, "unsupported": 0},
        "unresolved": {"total": 0, "supported": 0, "partially_supported": 0, "unsupported": 0},
        "world_constraint": {"total": 0, "supported": 0, "partially_supported": 0, "unsupported": 0},
        "other": {"total": 0, "supported": 0, "partially_supported": 0, "unsupported": 0},
    }


def init_subtype_counter() -> Dict[str, Dict[str, int]]:
    return {}


def update_subtype_counter(
    subtype_counter: Dict[str, Dict[str, int]],
    subtype: str,
    judgement: str,
) -> None:
    key = subtype or "other"

    if key not in subtype_counter:
        subtype_counter[key] = {
            "total": 0,
            "supported": 0,
            "partially_supported": 0,
            "unsupported": 0,
        }

    subtype_counter[key]["total"] += 1

    if judgement in {"supported", "partially_supported", "unsupported"}:
        subtype_counter[key][judgement] += 1
    else:
        subtype_counter[key]["unsupported"] += 1


def update_origin_counter(
    origin_counter: Dict[str, int],
    selected_evidence: List[Dict[str, Any]],
) -> None:
    for ev in selected_evidence:
        if not isinstance(ev, dict):
            continue

        origin = ev.get("candidate_origin") or "unknown"
        origin = str(origin)

        origin_counter[origin] = origin_counter.get(origin, 0) + 1


def main() -> None:
    input_files = sorted(SELECT_OUTPUT_DIR.glob("phase1_kg_rag_select_item_*.json"))

    if not input_files:
        print(f"[INFO] KG-RAG select json がありません: {SELECT_OUTPUT_DIR}")
        return

    items: List[Dict[str, Any]] = []

    judgement_counter = {
        "supported": 0,
        "partially_supported": 0,
        "unsupported": 0,
    }

    status_counter: Dict[str, int] = {}
    type_counter = init_type_counter()
    subtype_counter = init_subtype_counter()
    origin_counter: Dict[str, int] = {}

    parsed_files = 0
    failed_files = 0
    skipped_manifest = 0

    for path in input_files:
        try:
            if path.name == "phase1_kg_rag_select_manifest.json":
                skipped_manifest += 1
                continue

            data = load_json(path)

            if not isinstance(data, dict):
                print(f"[SKIP] dictではありません: {path.name}")
                failed_files += 1
                continue

            data["_source_file"] = path.name
            item = build_item_summary(data)
            items.append(item)
            parsed_files += 1

            judgement = item["final_judgement"]
            if judgement in judgement_counter:
                judgement_counter[judgement] += 1
            else:
                judgement_counter["unsupported"] += 1

            status = item["status"]
            status_counter[status] = status_counter.get(status, 0) + 1

            item_type = item["item_type"]
            if item_type not in type_counter:
                item_type = "other"

            type_counter[item_type]["total"] += 1

            if judgement in {"supported", "partially_supported", "unsupported"}:
                type_counter[item_type][judgement] += 1
            else:
                type_counter[item_type]["unsupported"] += 1

            update_subtype_counter(
                subtype_counter=subtype_counter,
                subtype=item.get("subtype", ""),
                judgement=judgement,
            )

            update_origin_counter(
                origin_counter=origin_counter,
                selected_evidence=safe_list(item.get("selected_evidence", [])),
            )

        except Exception as e:
            print(f"[FAIL] {path.name}: {e}")
            failed_files += 1

    items.sort(key=lambda x: x.get("item_id", ""))

    output = {
        "phase": "phase1-kg-rag-verified-items",
        "source_stage": "phase1-3-kg-rag",
        "summary": {
            "select_files_found": len(input_files),
            "parsed_files": parsed_files,
            "failed_files": failed_files,
            "skipped_manifest": skipped_manifest,

            "total_items": len(items),
            "supported": judgement_counter["supported"],
            "partially_supported": judgement_counter["partially_supported"],
            "unsupported": judgement_counter["unsupported"],

            "status_counts": status_counter,
            "item_type_breakdown": type_counter,
            "subtype_breakdown": subtype_counter,
            "selected_evidence_origin_counter": origin_counter,
        },
        "items": items,
    }

    summary_view = {
        "phase": "phase1-kg-rag-verified-items-summary",
        "source_stage": "phase1-3-kg-rag",
        "total_items": len(items),
        "supported": judgement_counter["supported"],
        "partially_supported": judgement_counter["partially_supported"],
        "unsupported": judgement_counter["unsupported"],
        "item_type_breakdown": type_counter,
        "subtype_breakdown": subtype_counter,
        "selected_evidence_origin_counter": origin_counter,
        "items": [
            {
                "item_id": x["item_id"],
                "item_type": x["item_type"],
                "subtype": x["subtype"],
                "verification_focus": x["verification_focus"],
                "claim_text": x["claim_text"],
                "retrieval_method": x["retrieval_method"],
                "final_judgement": x["final_judgement"],
                "claim_confidence": x["claim_confidence"],
                "num_selected_evidence": x["num_selected_evidence"],
                "num_direct_support_evidence": x["num_direct_support_evidence"],
                "num_vector_plus_kg_evidence": x["num_vector_plus_kg_evidence"],
                "selected_evidence_texts": x["selected_evidence_texts"],
                "retrieval_origins_used": x["retrieval_origins_used"],
            }
            for x in items
        ],
    }

    output_path = SELECT_OUTPUT_DIR / OUTPUT_FILENAME
    summary_path = SELECT_OUTPUT_DIR / SUMMARY_FILENAME

    save_json(output_path, output)
    save_json(summary_path, summary_view)

    print("[DONE] KG-RAG verified items build finished")
    print(f"output full   : {output_path}")
    print(f"output summary: {summary_path}")
    print(f"select_files_found    : {len(input_files)}")
    print(f"parsed_files          : {parsed_files}")
    print(f"failed_files          : {failed_files}")
    print(f"skipped_manifest      : {skipped_manifest}")
    print(f"total_items           : {len(items)}")
    print(f"supported             : {judgement_counter['supported']}")
    print(f"partially_supported   : {judgement_counter['partially_supported']}")
    print(f"unsupported           : {judgement_counter['unsupported']}")


if __name__ == "__main__":
    main()