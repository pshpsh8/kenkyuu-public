import json
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# Path settings
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "outputs_evidence_based_memory"

INPUT_MEMORY_PATH = INPUT_DIR / "phase1_evidence_based_memory_for_outline.json"

OUTPUT_DIR = BASE_DIR / "phase2_inputs"

OUTPUT_REQUIRED_PATH = OUTPUT_DIR / "phase1_outline_memory_required.json"
OUTPUT_NON_REQUIRED_PATH = OUTPUT_DIR / "phase1_outline_memory_non_required.json"
OUTPUT_SUMMARY_PATH = OUTPUT_DIR / "phase1_outline_memory_field_split_summary.json"


# ============================================================
# Field policy
# ============================================================

"""
Required fields:
    These fields are directly useful for Phase2 continuation outline generation.

Non-required fields:
    These fields are not directly needed by Phase2 generation,
    but should be kept for traceability, debugging, and explanation.
"""

REQUIRED_FIELDS = [
    "memory_id",
    "item_type",
    "memory_strength",
    "confidence",
    "outline_usage",
    "memory_text",
    "evidence_summary"
]


# ============================================================
# Basic utilities
# ============================================================

def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_value(item: dict, key: str, default=None):
    value = item.get(key, default)

    if value in [None, "", [], {}]:
        return default

    return value


# ============================================================
# Split logic
# ============================================================

def split_item_fields(item: dict):
    """
    Split one memory item into required fields and non-required fields.

    Required file keeps only fields that Phase2 outline generation directly needs.
    Non-required file keeps all remaining fields with the same memory_id.
    """

    required_item = {}

    for field in REQUIRED_FIELDS:
        required_item[field] = get_value(item, field, "")

    non_required_item = {
        "memory_id": get_value(item, "memory_id", "")
    }

    for key, value in item.items():
        if key not in REQUIRED_FIELDS:
            non_required_item[key] = value

    return required_item, non_required_item


def split_memory_fields(memory_items: list):
    required_items = []
    non_required_items = []

    for item in memory_items:
        if not isinstance(item, dict):
            continue

        required_item, non_required_item = split_item_fields(item)

        required_items.append(required_item)
        non_required_items.append(non_required_item)

    return required_items, non_required_items


# ============================================================
# Summary
# ============================================================

def build_summary(required_items: list, non_required_items: list):
    type_counter = Counter()
    strength_counter = Counter()
    outline_usage_counter = Counter()
    type_strength_counter = defaultdict(Counter)

    for item in required_items:
        item_type = item.get("item_type", "unknown")
        memory_strength = item.get("memory_strength", "unknown")
        outline_usage = item.get("outline_usage", "unknown")

        type_counter[item_type] += 1
        strength_counter[memory_strength] += 1
        outline_usage_counter[outline_usage] += 1
        type_strength_counter[item_type][memory_strength] += 1

    type_breakdown = {}

    for item_type, counter in type_strength_counter.items():
        type_breakdown[item_type] = {
            "total": type_counter[item_type],
            "strong": counter.get("strong", 0),
            "weak": counter.get("weak", 0)
        }

    summary = {
        "name": "phase1_outline_memory_field_split",
        "source_file": str(INPUT_MEMORY_PATH),
        "description": (
            "Phase1 evidence-based memory fields were split into Phase2-required fields "
            "and non-required trace fields. No information was deleted."
        ),
        "total_items": len(required_items),
        "required_output_file": str(OUTPUT_REQUIRED_PATH),
        "non_required_output_file": str(OUTPUT_NON_REQUIRED_PATH),
        "required_fields": REQUIRED_FIELDS,
        "non_required_policy": (
            "All fields not included in required_fields are stored in the non-required file "
            "for traceability and later inspection."
        ),
        "memory_strength_counts": dict(strength_counter),
        "outline_usage_counts": dict(outline_usage_counter),
        "item_type_counts": dict(type_counter),
        "item_type_breakdown": type_breakdown,
        "phase2_usage_note": {
            "required_file": (
                "Use this file as the direct input for Phase2 continuation outline generation."
            ),
            "non_required_file": (
                "Do not use this file as direct generation input. "
                "Use it only when checking evidence, debugging, or explaining the source of a memory item."
            )
        }
    }

    return summary


# ============================================================
# Validation
# ============================================================

def validate_outputs(required_items: list, non_required_items: list):
    print()
    print("Validation:")
    print(f"- Required items: {len(required_items)}")
    print(f"- Non-required items: {len(non_required_items)}")

    if len(required_items) != len(non_required_items):
        print("WARNING: Required and non-required item counts do not match.")

    if required_items:
        missing_memory_text = sum(
            1 for item in required_items
            if not item.get("memory_text")
        )

        if missing_memory_text > 0:
            print(f"WARNING: {missing_memory_text} required items have empty memory_text.")

    strength_counter = Counter(
        item.get("memory_strength", "unknown")
        for item in required_items
    )

    print(f"- Memory strength counts: {dict(strength_counter)}")


# ============================================================
# Main
# ============================================================

def main():
    memory_items = load_json(INPUT_MEMORY_PATH)

    if not isinstance(memory_items, list):
        raise ValueError(
            "Input memory file must be a list. "
            "Please make sure phase1_evidence_based_memory_for_outline.json is a pure memory list."
        )

    required_items, non_required_items = split_memory_fields(memory_items)
    summary = build_summary(required_items, non_required_items)

    save_json(required_items, OUTPUT_REQUIRED_PATH)
    save_json(non_required_items, OUTPUT_NON_REQUIRED_PATH)
    save_json(summary, OUTPUT_SUMMARY_PATH)

    print("Phase1 outline memory fields have been split.")
    print()
    print("Input:")
    print(f"- Memory file: {INPUT_MEMORY_PATH}")

    print()
    print("Output:")
    print(f"- Required fields for Phase2: {OUTPUT_REQUIRED_PATH}")
    print(f"- Non-required fields for trace: {OUTPUT_NON_REQUIRED_PATH}")
    print(f"- Field split summary: {OUTPUT_SUMMARY_PATH}")

    validate_outputs(required_items, non_required_items)


if __name__ == "__main__":
    main()