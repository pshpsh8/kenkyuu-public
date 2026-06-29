import json
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# Path settings
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_MEMORY_DIR = BASE_DIR / "outputs_memory"

CORE_MEMORY_PATH = INPUT_MEMORY_DIR / "phase1_core_memory_supported.json"
CANDIDATE_MEMORY_PATH = INPUT_MEMORY_DIR / "phase1_candidate_memory_partially_supported.json"
EXCLUDED_MEMORY_PATH = INPUT_MEMORY_DIR / "phase1_excluded_memory_unsupported.json"

OUTPUT_DIR = BASE_DIR / "outputs_evidence_based_memory"

OUTPUT_EVIDENCE_BASED_MEMORY_PATH = OUTPUT_DIR / "phase1_evidence_based_memory_for_outline.json"
OUTPUT_MEMORY_BY_TYPE_PATH = OUTPUT_DIR / "phase1_evidence_based_memory_by_type.json"
OUTPUT_MEMORY_SUMMARY_PATH = OUTPUT_DIR / "phase1_evidence_based_memory_summary.json"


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
# Memory conversion
# ============================================================

def convert_to_outline_memory(item: dict, memory_strength: str):
    """
    Convert Phase1 verified memory item to outline-ready memory item.

    memory_strength:
        - strong
        - weak
    """

    if memory_strength == "strong":
        confidence = "high"
        outline_usage = "hard_constraint"
        usage_instruction = (
            "Use this memory as a hard constraint for continuation outline generation. "
            "The outline should preserve this information and avoid contradictions."
        )

    elif memory_strength == "weak":
        confidence = "medium"
        outline_usage = "soft_reference"
        usage_instruction = (
            "Use this memory only as a soft reference for continuation outline generation. "
            "Do not treat it as a fully verified fact. "
            "Do not let it override strong memory."
        )

    else:
        raise ValueError(f"Unknown memory_strength: {memory_strength}")

    outline_memory_item = {
        "memory_id": get_value(item, "memory_id"),
        "source_item_id": get_value(item, "source_item_id"),
        "item_type": get_value(item, "item_type", "unknown"),

        "memory_strength": memory_strength,
        "confidence": confidence,
        "outline_usage": outline_usage,

        "memory_text": get_value(item, "memory_text", ""),
        "claim": get_value(item, "claim", ""),

        "judgement_status": get_value(item, "judgement_status", "unknown"),
        "original_memory_status": get_value(item, "memory_status", "unknown"),

        "evidence_summary": get_value(item, "evidence_summary", ""),
        "evidence": get_value(item, "evidence", []),

        "usage_instruction": usage_instruction,
        "notes": get_value(item, "notes", "")
    }

    return outline_memory_item


def build_outline_memory_items(core_memory: list, candidate_memory: list):
    outline_memory_items = []

    for item in core_memory:
        outline_memory_items.append(
            convert_to_outline_memory(item, memory_strength="strong")
        )

    for item in candidate_memory:
        outline_memory_items.append(
            convert_to_outline_memory(item, memory_strength="weak")
        )

    return outline_memory_items


# ============================================================
# Grouping
# ============================================================

def build_memory_by_type(outline_memory_items: list):
    grouped = defaultdict(list)

    for item in outline_memory_items:
        item_type = item.get("item_type", "unknown")
        grouped[item_type].append(item)

    type_order = [
        "character",
        "organization",
        "term",
        "relation",
        "event",
        "world_constraint",
        "unresolved",
        "unknown"
    ]

    result = {}

    for item_type in type_order:
        if item_type in grouped:
            result[item_type] = grouped[item_type]

    for item_type, items in grouped.items():
        if item_type not in result:
            result[item_type] = items

    return result


# ============================================================
# Summary
# ============================================================

def build_summary(outline_memory_items: list, excluded_memory: list):
    type_counter = Counter()
    strength_counter = Counter()
    type_strength_counter = defaultdict(Counter)
    excluded_type_counter = Counter()

    for item in outline_memory_items:
        item_type = item.get("item_type", "unknown")
        memory_strength = item.get("memory_strength", "unknown")

        type_counter[item_type] += 1
        strength_counter[memory_strength] += 1
        type_strength_counter[item_type][memory_strength] += 1

    for item in excluded_memory:
        item_type = item.get("item_type", "unknown")
        excluded_type_counter[item_type] += 1

    type_breakdown = {}
    all_types = set(type_counter.keys()) | set(excluded_type_counter.keys())

    for item_type in sorted(all_types):
        strong_count = type_strength_counter[item_type].get("strong", 0)
        weak_count = type_strength_counter[item_type].get("weak", 0)
        excluded_count = excluded_type_counter.get(item_type, 0)

        type_breakdown[item_type] = {
            "outline_usable_total": strong_count + weak_count,
            "strong_memory": strong_count,
            "weak_memory": weak_count,
            "excluded_memory": excluded_count
        }

    summary = {
        "total_outline_memory_items": len(outline_memory_items),
        "strong_memory_count": strength_counter.get("strong", 0),
        "weak_memory_count": strength_counter.get("weak", 0),
        "excluded_memory_count": len(excluded_memory),

        "memory_strength_counts": dict(strength_counter),
        "item_type_counts_in_outline_memory": dict(type_counter),
        "excluded_item_type_counts": dict(excluded_type_counter),
        "item_type_breakdown": type_breakdown,

        "outline_usage_policy": {
            "strong_memory": {
                "source": "supported",
                "usage": "hard_constraint",
                "description": (
                    "Strong memory is treated as verified information. "
                    "Phase2 continuation outline generation should preserve it and avoid contradictions."
                )
            },
            "weak_memory": {
                "source": "partially_supported",
                "usage": "soft_reference",
                "description": (
                    "Weak memory is treated as optional contextual information. "
                    "It can be used when relevant, but must not override strong memory."
                )
            },
            "excluded_memory": {
                "source": "unsupported",
                "usage": "not_used_in_outline_generation",
                "description": (
                    "Excluded memory is not used for Phase2 continuation outline generation. "
                    "It is kept only for error analysis."
                )
            }
        }
    }

    return summary


def build_summary_with_meta(summary: dict):
    """
    Put meta information into summary file, not into the Phase2 memory input file.
    """

    summary_with_meta = {
        "name": "phase1_evidence_based_memory_for_outline",
        "source": "Phase1 final revised baseline",
        "role": "Input memory for Phase2 continuation outline generation",
        "description": (
            "Evidence-based memory for Phase2 continuation outline generation. "
            "This memory set is built from Phase1 item-level evidence verification. "
            "Supported items are used as strong memory, partially_supported items are used as weak memory, "
            "and unsupported items are excluded from outline generation."
        ),
        "input_files": {
            "strong_memory_source": str(CORE_MEMORY_PATH),
            "weak_memory_source": str(CANDIDATE_MEMORY_PATH),
            "excluded_memory_source": str(EXCLUDED_MEMORY_PATH)
        },
        "output_files": {
            "outline_memory": str(OUTPUT_EVIDENCE_BASED_MEMORY_PATH),
            "memory_by_type": str(OUTPUT_MEMORY_BY_TYPE_PATH),
            "summary": str(OUTPUT_MEMORY_SUMMARY_PATH)
        }
    }

    summary_with_meta.update(summary)
    return summary_with_meta


# ============================================================
# Main builder
# ============================================================

def build_evidence_based_memory_for_outline(
    core_memory: list,
    candidate_memory: list,
    excluded_memory: list
):
    outline_memory_items = build_outline_memory_items(
        core_memory=core_memory,
        candidate_memory=candidate_memory
    )

    memory_by_type = build_memory_by_type(outline_memory_items)
    summary = build_summary(outline_memory_items, excluded_memory)
    summary_with_meta = build_summary_with_meta(summary)

    return outline_memory_items, memory_by_type, summary_with_meta


# ============================================================
# Validation
# ============================================================

def validate_outputs(summary: dict):
    strong_count = summary["strong_memory_count"]
    weak_count = summary["weak_memory_count"]
    excluded_count = summary["excluded_memory_count"]
    total_outline = summary["total_outline_memory_items"]

    print()
    print("Validation:")
    print(f"- Strong memory: {strong_count}")
    print(f"- Weak memory: {weak_count}")
    print(f"- Excluded memory: {excluded_count}")
    print(f"- Outline usable total: {total_outline}")

    if total_outline != strong_count + weak_count:
        print("WARNING: Outline total does not match strong + weak memory count.")

    if strong_count == 0:
        print("WARNING: No strong memory found.")

    if weak_count == 0:
        print("WARNING: No weak memory found.")


# ============================================================
# Main
# ============================================================

def main():
    core_memory = load_json(CORE_MEMORY_PATH)
    candidate_memory = load_json(CANDIDATE_MEMORY_PATH)
    excluded_memory = load_json(EXCLUDED_MEMORY_PATH)

    if not isinstance(core_memory, list):
        raise ValueError("Core memory file must be a list.")

    if not isinstance(candidate_memory, list):
        raise ValueError("Candidate memory file must be a list.")

    if not isinstance(excluded_memory, list):
        raise ValueError("Excluded memory file must be a list.")

    outline_memory_items, memory_by_type, summary_with_meta = build_evidence_based_memory_for_outline(
        core_memory=core_memory,
        candidate_memory=candidate_memory,
        excluded_memory=excluded_memory
    )

    # Save pure memory list for Phase2 outline generation.
    save_json(outline_memory_items, OUTPUT_EVIDENCE_BASED_MEMORY_PATH)

    # Save memory grouped by item_type for inspection or optional type-wise use.
    save_json(memory_by_type, OUTPUT_MEMORY_BY_TYPE_PATH)

    # Save meta information, statistics, and policy separately.
    save_json(summary_with_meta, OUTPUT_MEMORY_SUMMARY_PATH)

    print("Evidence-based memory for outline has been built.")

    print()
    print("Input:")
    print(f"- Core memory: {CORE_MEMORY_PATH}")
    print(f"- Candidate memory: {CANDIDATE_MEMORY_PATH}")
    print(f"- Excluded memory: {EXCLUDED_MEMORY_PATH}")

    print()
    print("Output:")
    print(f"- Evidence-based memory for outline: {OUTPUT_EVIDENCE_BASED_MEMORY_PATH}")
    print(f"- Evidence-based memory by type: {OUTPUT_MEMORY_BY_TYPE_PATH}")
    print(f"- Evidence-based memory summary: {OUTPUT_MEMORY_SUMMARY_PATH}")

    validate_outputs(summary_with_meta)


if __name__ == "__main__":
    main()