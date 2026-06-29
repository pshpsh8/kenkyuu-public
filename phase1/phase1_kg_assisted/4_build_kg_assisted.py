import json
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# Path settings
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

INPUT_PATH = SCRIPT_DIR / "outputs" / "phase1_kg_memory_for_outline.json"

OUTPUT_PATH = SCRIPT_DIR / "outputs" / "phase1_kg_assisted.json"
OUTPUT_SUMMARY_PATH = SCRIPT_DIR / "outputs" / "phase1_kg_assisted_summary.json"


# ============================================================
# Field-cleaning policy
# ============================================================

# This script does NOT reduce the number of related chunks.
# It only removes unnecessary debug / internal fields for Phase2 input.

CHUNK_PREVIEW_MAX_LEN = None
EVENT_PREVIEW_MAX_LEN = None
WORLD_RULE_PREVIEW_MAX_LEN = None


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


def value_to_text(value):
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):
        texts = []
        for x in value:
            t = value_to_text(x)
            if t:
                texts.append(t)
        return " / ".join(texts)

    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)

    return str(value).strip()


def maybe_truncate_text(text, max_len=None):
    text = value_to_text(text)

    if max_len is None:
        return text

    if len(text) <= max_len:
        return text

    return text[:max_len] + "..."


def unique_keep_order(items):
    seen = set()
    results = []

    for item in items:
        text = value_to_text(item)

        if not text:
            continue

        if text in seen:
            continue

        seen.add(text)
        results.append(text)

    return results


def clean_name_list(items, max_len=None):
    results = []

    for item in unique_keep_order(items):
        results.append(maybe_truncate_text(item, max_len))

    return results


# ============================================================
# KG context cleaning
# ============================================================

def clean_matched_nodes(kg_context):
    """
    Keep matched node information useful for Phase2.
    Remove internal node_id and long description.
    """

    matched_nodes = kg_context.get("matched_nodes", [])

    results = []
    seen = set()

    for node in matched_nodes:
        if not isinstance(node, dict):
            continue

        node_name = value_to_text(node.get("node_name", ""))
        node_type = value_to_text(node.get("node_type", "unknown"))

        if not node_name:
            continue

        key = (node_name, node_type)

        if key in seen:
            continue

        seen.add(key)

        results.append({
            "name": node_name,
            "type": node_type
        })

    return results


def clean_related_chunks(kg_context):
    """
    Convert related_chunks into Phase2-readable chunk previews.

    Important:
        This function preserves ALL related_chunks after deduplication.
        It does NOT apply top-k truncation.
    """

    chunks = kg_context.get("related_chunks", [])

    results = []
    seen = set()

    for ch in chunks:
        if not isinstance(ch, dict):
            continue

        chunk_id = value_to_text(ch.get("chunk_id", ""))
        chapter = value_to_text(ch.get("chapter", ""))
        section = value_to_text(ch.get("section", ""))
        matched_node = value_to_text(ch.get("matched_node", ""))
        match_text = value_to_text(ch.get("match_text", ""))
        text_preview = maybe_truncate_text(
            ch.get("text_preview", ""),
            CHUNK_PREVIEW_MAX_LEN
        )

        if not text_preview:
            continue

        # Deduplicate exact same chunk preview.
        key = (chunk_id, text_preview, matched_node)

        if key in seen:
            continue

        seen.add(key)

        results.append({
            "chunk_id": chunk_id,
            "chapter": chapter,
            "section": section,
            "matched_node": matched_node,
            "match_text": match_text,
            "text_preview": text_preview
        })

    return results


def clean_kg_context(kg_context):
    """
    Convert full kg_context into Phase2 input kg_context.

    Removed:
        - neighbor_edges
        - internal node ids
        - full source / target edge structures
        - long evidence_text
        - debug fields

    Preserved:
        - matched nodes as name/type
        - related characters / organizations / terms / events / world rules
        - all related chunk previews
    """

    if not isinstance(kg_context, dict):
        kg_context = {}

    cleaned_context = {
        "kg_context_available": bool(kg_context.get("kg_context_available", False)),

        "matched_nodes": clean_matched_nodes(kg_context),

        "related_characters": clean_name_list(
            kg_context.get("related_characters", [])
        ),

        "related_organizations": clean_name_list(
            kg_context.get("related_organizations", [])
        ),

        "related_terms": clean_name_list(
            kg_context.get("related_terms", [])
        ),

        "related_events": clean_name_list(
            kg_context.get("related_events", []),
            max_len=EVENT_PREVIEW_MAX_LEN
        ),

        "related_world_rules": clean_name_list(
            kg_context.get("related_world_rules", []),
            max_len=WORLD_RULE_PREVIEW_MAX_LEN
        ),

        "related_chunk_previews": clean_related_chunks(kg_context)
    }

    return cleaned_context


# ============================================================
# Item conversion
# ============================================================

def convert_one_item(item):
    """
    Keep only fields needed by Phase2.
    Do not change memory status, strength, or judgement-derived fields.
    """

    kg_context = item.get("kg_context", {})

    output = {
        "memory_id": item.get("memory_id", ""),
        "item_type": item.get("item_type", "unknown"),
        "memory_strength": item.get("memory_strength", "unknown"),
        "confidence": item.get("confidence", "unknown"),
        "outline_usage": item.get("outline_usage", "unknown"),
        "memory_text": item.get("memory_text", ""),
        "evidence_summary": item.get("evidence_summary", ""),
        "kg_context": clean_kg_context(kg_context)
    }

    return output


def convert_items(items):
    outputs = []

    for item in items:
        if not isinstance(item, dict):
            continue

        outputs.append(convert_one_item(item))

    return outputs


# ============================================================
# Summary helpers
# ============================================================

def count_input_related_chunks(items):
    total = 0
    per_memory = {}

    for item in items:
        if not isinstance(item, dict):
            continue

        memory_id = item.get("memory_id", "")
        kg_context = item.get("kg_context", {})

        related_chunks = []

        if isinstance(kg_context, dict):
            related_chunks = kg_context.get("related_chunks", [])

        count = len(related_chunks) if isinstance(related_chunks, list) else 0

        total += count
        per_memory[memory_id] = count

    return total, per_memory


def count_output_related_chunks(items):
    total = 0
    per_memory = {}

    for item in items:
        if not isinstance(item, dict):
            continue

        memory_id = item.get("memory_id", "")
        kg_context = item.get("kg_context", {})

        related_chunks = []

        if isinstance(kg_context, dict):
            related_chunks = kg_context.get("related_chunk_previews", [])

        count = len(related_chunks) if isinstance(related_chunks, list) else 0

        total += count
        per_memory[memory_id] = count

    return total, per_memory


def find_chunk_count_mismatch(input_counts, output_counts, max_examples=20):
    mismatches = []

    for memory_id, input_count in input_counts.items():
        output_count = output_counts.get(memory_id, 0)

        if input_count != output_count:
            mismatches.append({
                "memory_id": memory_id,
                "input_related_chunks": input_count,
                "output_related_chunk_previews": output_count
            })

        if len(mismatches) >= max_examples:
            break

    return mismatches


# ============================================================
# Summary
# ============================================================

def build_summary(input_items, output_items):
    total_items = len(output_items)

    item_type_counter = Counter()
    memory_strength_counter = Counter()
    outline_usage_counter = Counter()

    matched_node_count_distribution = Counter()
    related_chunk_count_distribution = Counter()
    related_character_count_distribution = Counter()
    related_event_count_distribution = Counter()

    item_type_breakdown = defaultdict(lambda: {
        "total": 0,
        "strong": 0,
        "weak": 0,
        "avg_matched_nodes": 0.0,
        "avg_related_chunks": 0.0,
        "avg_related_events": 0.0
    })

    temp_matched_nodes_by_type = defaultdict(list)
    temp_chunks_by_type = defaultdict(list)
    temp_events_by_type = defaultdict(list)

    no_chunk_examples = []

    for item in output_items:
        item_type = item.get("item_type", "unknown")
        memory_strength = item.get("memory_strength", "unknown")
        outline_usage = item.get("outline_usage", "unknown")

        kg_context = item.get("kg_context", {})

        matched_node_count = len(kg_context.get("matched_nodes", []))
        related_chunk_count = len(kg_context.get("related_chunk_previews", []))
        related_character_count = len(kg_context.get("related_characters", []))
        related_event_count = len(kg_context.get("related_events", []))

        item_type_counter[item_type] += 1
        memory_strength_counter[memory_strength] += 1
        outline_usage_counter[outline_usage] += 1

        matched_node_count_distribution[str(matched_node_count)] += 1
        related_chunk_count_distribution[str(related_chunk_count)] += 1
        related_character_count_distribution[str(related_character_count)] += 1
        related_event_count_distribution[str(related_event_count)] += 1

        item_type_breakdown[item_type]["total"] += 1

        if memory_strength == "strong":
            item_type_breakdown[item_type]["strong"] += 1
        elif memory_strength == "weak":
            item_type_breakdown[item_type]["weak"] += 1

        temp_matched_nodes_by_type[item_type].append(matched_node_count)
        temp_chunks_by_type[item_type].append(related_chunk_count)
        temp_events_by_type[item_type].append(related_event_count)

        if related_chunk_count == 0 and len(no_chunk_examples) < 20:
            no_chunk_examples.append({
                "memory_id": item.get("memory_id", ""),
                "item_type": item_type,
                "memory_text": item.get("memory_text", "")
            })

    for item_type in item_type_breakdown:
        matched_counts = temp_matched_nodes_by_type[item_type]
        chunk_counts = temp_chunks_by_type[item_type]
        event_counts = temp_events_by_type[item_type]

        item_type_breakdown[item_type]["avg_matched_nodes"] = round(
            sum(matched_counts) / len(matched_counts),
            4
        ) if matched_counts else 0.0

        item_type_breakdown[item_type]["avg_related_chunks"] = round(
            sum(chunk_counts) / len(chunk_counts),
            4
        ) if chunk_counts else 0.0

        item_type_breakdown[item_type]["avg_related_events"] = round(
            sum(event_counts) / len(event_counts),
            4
        ) if event_counts else 0.0

    input_chunk_total, input_chunk_counts = count_input_related_chunks(input_items)
    output_chunk_total, output_chunk_counts = count_output_related_chunks(output_items)

    chunk_count_mismatches = find_chunk_count_mismatch(
        input_counts=input_chunk_counts,
        output_counts=output_chunk_counts
    )

    summary = {
        "name": "phase1_kg_assisted_summary",
        "source_file": str(INPUT_PATH),
        "output_file": str(OUTPUT_PATH),
        "description": (
            "Phase2 input version of KG-assisted memory. "
            "This file removes unnecessary debug/internal KG fields, "
            "but preserves all related chunk previews from the full KG-assisted memory."
        ),

        "total_items": total_items,
        "item_type_counts": dict(item_type_counter),
        "memory_strength_counts": dict(memory_strength_counter),
        "outline_usage_counts": dict(outline_usage_counter),

        "matched_node_count_distribution": dict(matched_node_count_distribution),
        "related_chunk_count_distribution": dict(related_chunk_count_distribution),
        "related_character_count_distribution": dict(related_character_count_distribution),
        "related_event_count_distribution": dict(related_event_count_distribution),

        "item_type_breakdown": dict(item_type_breakdown),
        "no_related_chunk_examples": no_chunk_examples,

        "chunk_preservation_check": {
            "input_total_related_chunks": input_chunk_total,
            "output_total_related_chunk_previews": output_chunk_total,
            "chunk_count_preserved": input_chunk_total == output_chunk_total,
            "mismatch_count": len(chunk_count_mismatches),
            "mismatch_examples": chunk_count_mismatches
        },

        "field_cleaning_policy": {
            "kept_top_level_fields": [
                "memory_id",
                "item_type",
                "memory_strength",
                "confidence",
                "outline_usage",
                "memory_text",
                "evidence_summary",
                "kg_context"
            ],
            "kept_kg_context_fields": [
                "kg_context_available",
                "matched_nodes",
                "related_characters",
                "related_organizations",
                "related_terms",
                "related_events",
                "related_world_rules",
                "related_chunk_previews"
            ],
            "removed_fields": [
                "kg_context.neighbor_edges",
                "kg_context.matched_nodes.node_id",
                "kg_context.matched_nodes.description",
                "source / target edge structures",
                "long evidence_text",
                "debug/intermediate KG fields"
            ],
            "important_note": (
                "This script does not apply top-k truncation to related chunks. "
                "All related_chunks from the full KG-assisted memory are preserved as related_chunk_previews."
            )
        },

        "usage": {
            "phase2_input_role": (
                "Use this file as KG-assisted input for Phase2 outline generation."
            ),
            "full_debug_file": (
                "Use phase1_kg_memory_for_outline.json for checking full KG context, neighbor edges, and evidence traces."
            ),
            "baseline_to_compare": (
                "Compare against phase1_outline_memory_required.json, which does not include KG context."
            )
        }
    }

    return summary


# ============================================================
# Report
# ============================================================

def print_report(summary):
    print("Phase2 KG-assisted input has been built.")
    print()
    print("Input:")
    print(f"- {INPUT_PATH}")
    print()
    print("Outputs:")
    print(f"- KG-assisted Phase2 input: {OUTPUT_PATH}")
    print(f"- Summary: {OUTPUT_SUMMARY_PATH}")
    print()
    print("Validation:")
    print(f"- Total items: {summary['total_items']}")
    print(f"- Item type counts: {summary['item_type_counts']}")
    print(f"- Memory strength counts: {summary['memory_strength_counts']}")
    print(f"- Outline usage counts: {summary['outline_usage_counts']}")
    print(f"- Matched node count distribution: {summary['matched_node_count_distribution']}")
    print(f"- Related chunk count distribution: {summary['related_chunk_count_distribution']}")
    print()
    print("Chunk preservation check:")
    chunk_check = summary["chunk_preservation_check"]
    print(f"- Input total related chunks: {chunk_check['input_total_related_chunks']}")
    print(f"- Output total related chunk previews: {chunk_check['output_total_related_chunk_previews']}")
    print(f"- Chunk count preserved: {chunk_check['chunk_count_preserved']}")
    print(f"- Mismatch count: {chunk_check['mismatch_count']}")

    if not chunk_check["chunk_count_preserved"]:
        print("WARNING: Some related chunks were not preserved. Check mismatch_examples in summary.")


# ============================================================
# Main
# ============================================================

def main():
    input_items = load_json(INPUT_PATH)

    if not isinstance(input_items, list):
        raise ValueError("Input KG memory file must be a list.")

    output_items = convert_items(input_items)

    summary = build_summary(
        input_items=input_items,
        output_items=output_items
    )

    save_json(output_items, OUTPUT_PATH)
    save_json(summary, OUTPUT_SUMMARY_PATH)

    print_report(summary)


if __name__ == "__main__":
    main()