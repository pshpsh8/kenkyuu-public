import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from phase2_config import (
    STORY_BIBLE_PATH,
    REQUIRED_MEMORY_PATH,
    NON_REQUIRED_MEMORY_PATH,
    LOG_DIR,
    ensure_output_dirs,
    PHASE2_INPUT_NOTE,
)


# =========================
# Output files
# =========================

OUTPUT_JSON_PATH = LOG_DIR / "phase2_input_check_report.json"
OUTPUT_TXT_PATH = LOG_DIR / "phase2_input_check_report.txt"


# =========================
# Basic utilities
# =========================

def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_memory_list(data):
    """
    Phase1 memory file may be:
    1. {"count": ..., "memory": [...]}
    2. [...]

    This function normalizes both formats.
    """
    if isinstance(data, dict) and "memory" in data:
        return data["memory"]

    if isinstance(data, list):
        return data

    raise ValueError("Unknown memory file format. Expected dict with 'memory' or list.")


def safe_len(value):
    if value is None:
        return 0

    if isinstance(value, (list, dict, str)):
        return len(value)

    return 1


# =========================
# Story Bible check
# =========================

def check_story_bible(story_bible):
    expected_keys = [
        "characters",
        "organizations",
        "terms",
        "relations",
        "events",
        "unresolved_mentions",
        "world_constraints",
    ]

    result = {
        "exists": True,
        "top_level_keys": list(story_bible.keys()) if isinstance(story_bible, dict) else [],
        "expected_key_counts": {},
        "missing_expected_keys": [],
    }

    for key in expected_keys:
        if isinstance(story_bible, dict) and key in story_bible:
            result["expected_key_counts"][key] = safe_len(story_bible[key])
        else:
            result["expected_key_counts"][key] = 0
            result["missing_expected_keys"].append(key)

    return result


# =========================
# Required memory check
# =========================

def check_required_memory(required_memory):
    required_fields = [
        "memory_id",
        "item_type",
        "memory_strength",
        "outline_usage",
        "memory_text",
        "selected_evidence_texts",
        "evidence_chunks",
    ]

    memory_ids = []
    missing_fields = defaultdict(list)
    empty_selected_evidence = []
    empty_evidence_chunks = []
    invalid_strength_items = []
    invalid_outline_usage_items = []

    item_type_counter = Counter()
    strength_counter = Counter()
    outline_usage_counter = Counter()

    for idx, item in enumerate(required_memory):
        memory_id = item.get("memory_id", f"__NO_MEMORY_ID_AT_INDEX_{idx}")
        memory_ids.append(memory_id)

        for field in required_fields:
            if field not in item:
                missing_fields[field].append(memory_id)

        item_type_counter[item.get("item_type", "__MISSING__")] += 1
        strength_counter[item.get("memory_strength", "__MISSING__")] += 1
        outline_usage_counter[item.get("outline_usage", "__MISSING__")] += 1

        if item.get("memory_strength") not in {"strong", "weak"}:
            invalid_strength_items.append(memory_id)

        outline_usage = item.get("outline_usage")

        if item.get("memory_strength") == "strong":
            if outline_usage != "must_use_as_consistency_constraint":
                invalid_outline_usage_items.append(memory_id)

        if item.get("memory_strength") == "weak":
            if outline_usage != "may_use_as_reference_with_caution":
                invalid_outline_usage_items.append(memory_id)

        if not item.get("selected_evidence_texts"):
            empty_selected_evidence.append(memory_id)

        if not item.get("evidence_chunks"):
            empty_evidence_chunks.append(memory_id)

    duplicate_ids = [
        memory_id
        for memory_id, count in Counter(memory_ids).items()
        if count > 1
    ]

    manual_unresolved_candidates = [
        item for item in required_memory
        if item.get("item_type") == "unresolved"
    ]

    result = {
        "total_required_memory": len(required_memory),
        "unique_memory_id_count": len(set(memory_ids)),
        "duplicate_memory_ids": duplicate_ids,
        "memory_strength_counts": dict(strength_counter),
        "item_type_counts": dict(item_type_counter),
        "outline_usage_counts": dict(outline_usage_counter),
        "missing_fields": {k: v for k, v in missing_fields.items()},
        "invalid_strength_items": invalid_strength_items,
        "invalid_outline_usage_items": invalid_outline_usage_items,
        "empty_selected_evidence_texts": empty_selected_evidence,
        "empty_evidence_chunks": empty_evidence_chunks,
        "manual_unresolved_candidates": manual_unresolved_candidates,
    }

    return result


# =========================
# Non-required memory check
# =========================

def check_non_required_memory(non_required_memory):
    memory_ids = []
    judgement_counter = Counter()
    strength_counter = Counter()
    item_type_counter = Counter()

    for idx, item in enumerate(non_required_memory):
        memory_id = item.get("memory_id", f"__NO_MEMORY_ID_AT_INDEX_{idx}")
        memory_ids.append(memory_id)

        judgement_counter[item.get("final_judgement", "__MISSING__")] += 1
        strength_counter[item.get("memory_strength", "__MISSING__")] += 1
        item_type_counter[item.get("item_type", "__MISSING__")] += 1

    duplicate_ids = [
        memory_id
        for memory_id, count in Counter(memory_ids).items()
        if count > 1
    ]

    return {
        "total_non_required_memory": len(non_required_memory),
        "unique_memory_id_count": len(set(memory_ids)),
        "duplicate_memory_ids": duplicate_ids,
        "final_judgement_counts": dict(judgement_counter),
        "memory_strength_counts": dict(strength_counter),
        "item_type_counts": dict(item_type_counter),
    }


# =========================
# Alignment check
# =========================

def check_required_non_required_alignment(required_memory, non_required_memory):
    required_ids = {item.get("memory_id") for item in required_memory}
    non_required_ids = {item.get("memory_id") for item in non_required_memory}

    missing_in_non_required = sorted(required_ids - non_required_ids)
    missing_in_required = sorted(non_required_ids - required_ids)

    return {
        "required_id_count": len(required_ids),
        "non_required_id_count": len(non_required_ids),
        "ids_missing_in_non_required": missing_in_non_required,
        "ids_missing_in_required": missing_in_required,
        "is_fully_aligned": not missing_in_non_required and not missing_in_required,
    }


# =========================
# Text report
# =========================

def build_text_report(report):
    lines = []

    lines.append("Phase2 Input Check Report")
    lines.append("=" * 40)
    lines.append(f"Generated at: {report['generated_at']}")
    lines.append("")

    lines.append("[Files]")
    for name, path in report["files"].items():
        lines.append(f"- {name}: {path}")
    lines.append("")

    lines.append("[Story Bible]")
    story = report["story_bible_check"]
    lines.append(f"- Top-level keys: {story['top_level_keys']}")
    lines.append(f"- Expected key counts: {story['expected_key_counts']}")
    lines.append(f"- Missing expected keys: {story['missing_expected_keys']}")
    lines.append("")

    lines.append("[Required Memory]")
    req = report["required_memory_check"]
    lines.append(f"- Total: {req['total_required_memory']}")
    lines.append(f"- Unique memory_id count: {req['unique_memory_id_count']}")
    lines.append(f"- Duplicate memory_ids: {req['duplicate_memory_ids']}")
    lines.append(f"- Memory strength counts: {req['memory_strength_counts']}")
    lines.append(f"- Item type counts: {req['item_type_counts']}")
    lines.append(f"- Outline usage counts: {req['outline_usage_counts']}")
    lines.append(f"- Missing fields: {req['missing_fields']}")
    lines.append(f"- Invalid strength items: {req['invalid_strength_items']}")
    lines.append(f"- Invalid outline_usage items: {req['invalid_outline_usage_items']}")
    lines.append(f"- Empty selected_evidence_texts: {len(req['empty_selected_evidence_texts'])}")
    lines.append(f"- Empty evidence_chunks: {len(req['empty_evidence_chunks'])}")
    lines.append(f"- Manual unresolved candidates: {len(req['manual_unresolved_candidates'])}")

    for item in req["manual_unresolved_candidates"]:
        lines.append(
            f"  - {item.get('memory_id')} | "
            f"strength={item.get('memory_strength')} | "
            f"text={item.get('memory_text')}"
        )

    lines.append("")

    lines.append("[Non-required Memory]")
    non_req = report["non_required_memory_check"]
    lines.append(f"- Total: {non_req['total_non_required_memory']}")
    lines.append(f"- Unique memory_id count: {non_req['unique_memory_id_count']}")
    lines.append(f"- Duplicate memory_ids: {non_req['duplicate_memory_ids']}")
    lines.append(f"- Final judgement counts: {non_req['final_judgement_counts']}")
    lines.append(f"- Memory strength counts: {non_req['memory_strength_counts']}")
    lines.append(f"- Item type counts: {non_req['item_type_counts']}")
    lines.append("")

    lines.append("[Required / Non-required Alignment]")
    align = report["alignment_check"]
    lines.append(f"- Required id count: {align['required_id_count']}")
    lines.append(f"- Non-required id count: {align['non_required_id_count']}")
    lines.append(f"- Fully aligned: {align['is_fully_aligned']}")
    lines.append(f"- IDs missing in non_required: {align['ids_missing_in_non_required']}")
    lines.append(f"- IDs missing in required: {align['ids_missing_in_required']}")
    lines.append("")

    lines.append("[Research Note]")
    lines.append(PHASE2_INPUT_NOTE)

    return "\n".join(lines)


# =========================
# Main
# =========================

def main():
    ensure_output_dirs()

    story_bible = load_json(STORY_BIBLE_PATH)
    required_data = load_json(REQUIRED_MEMORY_PATH)
    non_required_data = load_json(NON_REQUIRED_MEMORY_PATH)

    required_memory = get_memory_list(required_data)
    non_required_memory = get_memory_list(non_required_data)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "files": {
            "story_bible": str(STORY_BIBLE_PATH),
            "required_memory": str(REQUIRED_MEMORY_PATH),
            "non_required_memory": str(NON_REQUIRED_MEMORY_PATH),
        },
        "story_bible_check": check_story_bible(story_bible),
        "required_memory_check": check_required_memory(required_memory),
        "non_required_memory_check": check_non_required_memory(non_required_memory),
        "alignment_check": check_required_non_required_alignment(
            required_memory,
            non_required_memory,
        ),
    }

    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    text_report = build_text_report(report)

    with OUTPUT_TXT_PATH.open("w", encoding="utf-8") as f:
        f.write(text_report)

    print(text_report)
    print("")
    print(f"Saved JSON report to: {OUTPUT_JSON_PATH}")
    print(f"Saved TXT report to: {OUTPUT_TXT_PATH}")


if __name__ == "__main__":
    main()