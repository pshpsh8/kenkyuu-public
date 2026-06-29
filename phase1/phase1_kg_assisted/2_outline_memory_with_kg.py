import json
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# Path settings
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]

INPUT_MEMORY_PATH = (
    PROJECT_ROOT
    / "phase1"
    / "phase1_single_process"
    / "phase2_inputs"
    / "phase1_outline_memory_required.json"
)

INPUT_KG_PATH = PROJECT_ROOT / "phase0" / "phase0_kg_with_chunks.json"

OUTPUT_DIR = SCRIPT_DIR / "outputs"

OUTPUT_ALIGNMENT_PATH = OUTPUT_DIR / "phase1_memory_kg_alignment.json"
OUTPUT_SUMMARY_PATH = OUTPUT_DIR / "phase1_memory_kg_alignment_summary.json"


# ============================================================
# Matching policy
# ============================================================

MATCH_TARGET_TYPES = {
    "Character",
    "Organization",
    "Concept",
    "Event",
    "WorldRule"
}

# Used when the same name appears in multiple node types.
TYPE_PRIORITY = {
    "Character": 1,
    "Organization": 2,
    "Concept": 3,
    "Event": 4,
    "WorldRule": 5
}

GENERIC_NAMES = {
    "世界",
    "物語",
    "人物",
    "組織",
    "用語",
    "事件",
    "ルール",
    "StoryWorld"
}

MAX_MATCHED_NODES_PER_MEMORY = 12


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


def is_non_empty(value):
    return value not in [None, "", [], {}]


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


def normalize_text(text):
    if text is None:
        return ""

    text = str(text)

    replacements = {
        " ": "",
        "　": "",
        "\n": "",
        "\t": "",
        "「": "",
        "」": "",
        "『": "",
        "』": "",
        "（": "(",
        "）": ")",
        "、": "",
        "。": "",
    }

    for src, tgt in replacements.items():
        text = text.replace(src, tgt)

    return text.strip()


def contains_text(haystack: str, needle: str):
    h = normalize_text(haystack)
    n = normalize_text(needle)

    if not h or not n:
        return False

    return n in h


def is_valid_match_name(name: str):
    if not name:
        return False

    name = str(name).strip()

    if len(name) <= 1:
        return False

    if name in GENERIC_NAMES:
        return False

    return True


# ============================================================
# KG helpers
# ============================================================

def extract_nodes_and_edges(kg_data):
    if not isinstance(kg_data, dict):
        return [], []

    nodes = kg_data.get("nodes", [])
    edges = kg_data.get("edges", [])

    if not isinstance(nodes, list):
        nodes = []

    if not isinstance(edges, list):
        edges = []

    return nodes, edges


def collect_match_target_nodes(nodes):
    """
    Collect non-Chunk KG nodes used for memory alignment.
    """

    targets = []

    for node in nodes:
        if not isinstance(node, dict):
            continue

        node_type = node.get("type")
        node_name = node.get("name")

        if node_type not in MATCH_TARGET_TYPES:
            continue

        if not is_valid_match_name(node_name):
            continue

        targets.append(node)

    # Longer names first.
    targets.sort(
        key=lambda x: (
            len(str(x.get("name", ""))),
            -TYPE_PRIORITY.get(x.get("type", "unknown"), 99)
        ),
        reverse=True
    )

    return targets


def get_aliases(node):
    aliases = node.get("aliases", [])

    if isinstance(aliases, str):
        return [aliases]

    if isinstance(aliases, list):
        return [str(x) for x in aliases if str(x).strip()]

    return []


def split_name_parts(name: str):
    """
    Split compound names such as 黒竜回収者・壱式.
    This helps match short aliases like 壱式.
    """

    if not name:
        return []

    separators = ["・", "／", "/", ":", "：", "-", "―", "－", "・"]

    parts = [str(name)]

    for sep in separators:
        new_parts = []
        for p in parts:
            new_parts.extend(p.split(sep))
        parts = new_parts

    results = []

    for p in parts:
        p = p.strip()
        if len(p) > 1 and p not in GENERIC_NAMES:
            results.append(p)

    return list(dict.fromkeys(results))


# ============================================================
# Matching logic
# ============================================================

def make_match_record(node, match_type, match_source, match_text):
    return {
        "node_id": node.get("id", ""),
        "node_name": node.get("name", ""),
        "node_type": node.get("type", "unknown"),
        "match_type": match_type,
        "match_source": match_source,
        "match_text": match_text,
        "description": node.get("description", "")
    }


def try_match_node_against_text(node, text, source_name):
    """
    Return match record if node matches given text.
    """

    if not text:
        return None

    node_name = node.get("name", "")

    # 1. Full node name match.
    if is_valid_match_name(node_name) and contains_text(text, node_name):
        return make_match_record(
            node=node,
            match_type="name_string_match",
            match_source=source_name,
            match_text=node_name
        )

    # 2. Alias match.
    for alias in get_aliases(node):
        if is_valid_match_name(alias) and contains_text(text, alias):
            return make_match_record(
                node=node,
                match_type="alias_string_match",
                match_source=source_name,
                match_text=alias
            )

    # 3. Name part match.
    # Example: memory has 壱式, node name is 黒竜回収者・壱式.
    for part in split_name_parts(node_name):
        if is_valid_match_name(part) and contains_text(text, part):
            return make_match_record(
                node=node,
                match_type="name_part_match",
                match_source=source_name,
                match_text=part
            )

    return None


def resolve_duplicate_matches(matches):
    """
    If the same node name is matched across multiple types,
    keep the one with higher type priority.

    Example:
        帝国 as Organization and Concept
        -> keep Organization
    """

    by_name = {}

    for match in matches:
        node_name = match.get("node_name", "")
        node_type = match.get("node_type", "unknown")
        priority = TYPE_PRIORITY.get(node_type, 99)

        if node_name not in by_name:
            by_name[node_name] = match
            continue

        old_type = by_name[node_name].get("node_type", "unknown")
        old_priority = TYPE_PRIORITY.get(old_type, 99)

        if priority < old_priority:
            by_name[node_name] = match

    return list(by_name.values())


def sort_matches(matches):
    match_type_priority = {
        "name_string_match": 1,
        "alias_string_match": 2,
        "name_part_match": 3
    }

    return sorted(
        matches,
        key=lambda x: (
            match_type_priority.get(x.get("match_type"), 99),
            TYPE_PRIORITY.get(x.get("node_type", "unknown"), 99),
            -len(str(x.get("node_name", "")))
        )
    )


def align_one_memory_item(memory_item, target_nodes):
    memory_text = value_to_text(memory_item.get("memory_text", ""))
    evidence_summary = value_to_text(memory_item.get("evidence_summary", ""))

    matches = []

    for node in target_nodes:
        match = try_match_node_against_text(
            node=node,
            text=memory_text,
            source_name="memory_text"
        )

        if match:
            matches.append(match)
            continue

        match = try_match_node_against_text(
            node=node,
            text=evidence_summary,
            source_name="evidence_summary"
        )

        if match:
            matches.append(match)

    matches = resolve_duplicate_matches(matches)
    matches = sort_matches(matches)

    if len(matches) > MAX_MATCHED_NODES_PER_MEMORY:
        matches = matches[:MAX_MATCHED_NODES_PER_MEMORY]

    alignment_status = "matched" if matches else "unmatched"

    result = {
        "memory_id": memory_item.get("memory_id", ""),
        "item_type": memory_item.get("item_type", "unknown"),
        "memory_strength": memory_item.get("memory_strength", "unknown"),
        "confidence": memory_item.get("confidence", "unknown"),
        "outline_usage": memory_item.get("outline_usage", "unknown"),
        "memory_text": memory_text,
        "evidence_summary": evidence_summary,

        "alignment_status": alignment_status,
        "matched_node_count": len(matches),
        "matched_nodes": matches
    }

    return result


def align_memory_with_kg(memory_items, kg_nodes):
    target_nodes = collect_match_target_nodes(kg_nodes)

    alignment_results = []

    for item in memory_items:
        if not isinstance(item, dict):
            continue

        aligned_item = align_one_memory_item(
            memory_item=item,
            target_nodes=target_nodes
        )

        alignment_results.append(aligned_item)

    return alignment_results, target_nodes


# ============================================================
# Summary
# ============================================================

def build_summary(alignment_results, target_nodes):
    total_items = len(alignment_results)
    matched_items = sum(
        1 for item in alignment_results
        if item.get("alignment_status") == "matched"
    )
    unmatched_items = total_items - matched_items

    item_type_counter = Counter()
    item_type_matched_counter = Counter()
    memory_strength_counter = Counter()
    node_type_match_counter = Counter()
    match_type_counter = Counter()
    match_source_counter = Counter()

    unmatched_by_type = Counter()
    matched_node_count_distribution = Counter()

    unmatched_examples = []

    for item in alignment_results:
        item_type = item.get("item_type", "unknown")
        memory_strength = item.get("memory_strength", "unknown")
        matched_node_count = item.get("matched_node_count", 0)

        item_type_counter[item_type] += 1
        memory_strength_counter[memory_strength] += 1
        matched_node_count_distribution[str(matched_node_count)] += 1

        if item.get("alignment_status") == "matched":
            item_type_matched_counter[item_type] += 1
        else:
            unmatched_by_type[item_type] += 1

            if len(unmatched_examples) < 20:
                unmatched_examples.append({
                    "memory_id": item.get("memory_id", ""),
                    "item_type": item_type,
                    "memory_text": item.get("memory_text", "")
                })

        for node in item.get("matched_nodes", []):
            node_type_match_counter[node.get("node_type", "unknown")] += 1
            match_type_counter[node.get("match_type", "unknown")] += 1
            match_source_counter[node.get("match_source", "unknown")] += 1

    target_node_type_counter = Counter(
        node.get("type", "unknown")
        for node in target_nodes
    )

    item_type_breakdown = {}

    for item_type, count in item_type_counter.items():
        matched = item_type_matched_counter.get(item_type, 0)
        unmatched = count - matched

        item_type_breakdown[item_type] = {
            "total": count,
            "matched": matched,
            "unmatched": unmatched,
            "match_rate": round(matched / count, 4) if count else 0.0
        }

    summary = {
        "name": "phase1_memory_kg_alignment_summary",
        "source_memory_file": str(INPUT_MEMORY_PATH),
        "source_kg_file": str(INPUT_KG_PATH),
        "description": (
            "Alignment result between Phase2 required outline memory and Phase0 KG nodes. "
            "This step only matches memory items to KG nodes. Neighbor edges and chunk context "
            "will be added in the next step."
        ),

        "total_memory_items": total_items,
        "matched_memory_items": matched_items,
        "unmatched_memory_items": unmatched_items,
        "match_rate": round(matched_items / total_items, 4) if total_items else 0.0,

        "target_node_count": len(target_nodes),
        "target_node_type_counts": dict(target_node_type_counter),

        "memory_strength_counts": dict(memory_strength_counter),
        "item_type_counts": dict(item_type_counter),
        "item_type_breakdown": item_type_breakdown,

        "matched_node_type_counts": dict(node_type_match_counter),
        "match_type_counts": dict(match_type_counter),
        "match_source_counts": dict(match_source_counter),
        "matched_node_count_distribution": dict(matched_node_count_distribution),

        "unmatched_by_type": dict(unmatched_by_type),
        "unmatched_examples": unmatched_examples,

        "matching_policy": {
            "target_node_types": sorted(list(MATCH_TARGET_TYPES)),
            "excluded_node_types": ["Chunk", "World"],
            "match_sources": ["memory_text", "evidence_summary"],
            "match_types": [
                "name_string_match",
                "alias_string_match",
                "name_part_match"
            ],
            "duplicate_name_policy": (
                "If the same node name appears in multiple types, keep the one with higher type priority."
            ),
            "type_priority": TYPE_PRIORITY,
            "max_matched_nodes_per_memory": MAX_MATCHED_NODES_PER_MEMORY
        }
    }

    return summary


# ============================================================
# Validation / reporting
# ============================================================

def print_report(summary):
    print("Phase1 memory-KG alignment has been built.")
    print()
    print("Input:")
    print(f"- Memory: {INPUT_MEMORY_PATH}")
    print(f"- KG: {INPUT_KG_PATH}")
    print()
    print("Output:")
    print(f"- Alignment: {OUTPUT_ALIGNMENT_PATH}")
    print(f"- Summary: {OUTPUT_SUMMARY_PATH}")
    print()
    print("Validation:")
    print(f"- Total memory items: {summary['total_memory_items']}")
    print(f"- Matched memory items: {summary['matched_memory_items']}")
    print(f"- Unmatched memory items: {summary['unmatched_memory_items']}")
    print(f"- Match rate: {summary['match_rate']}")
    print(f"- Target node type counts: {summary['target_node_type_counts']}")
    print(f"- Matched node type counts: {summary['matched_node_type_counts']}")
    print(f"- Match type counts: {summary['match_type_counts']}")
    print(f"- Unmatched by type: {summary['unmatched_by_type']}")


# ============================================================
# Main
# ============================================================

def main():
    memory_items = load_json(INPUT_MEMORY_PATH)
    kg_data = load_json(INPUT_KG_PATH)

    if not isinstance(memory_items, list):
        raise ValueError("Input memory file must be a list.")

    kg_nodes, kg_edges = extract_nodes_and_edges(kg_data)

    if not kg_nodes:
        raise ValueError("No KG nodes found.")

    alignment_results, target_nodes = align_memory_with_kg(
        memory_items=memory_items,
        kg_nodes=kg_nodes
    )

    summary = build_summary(
        alignment_results=alignment_results,
        target_nodes=target_nodes
    )

    save_json(alignment_results, OUTPUT_ALIGNMENT_PATH)
    save_json(summary, OUTPUT_SUMMARY_PATH)

    print_report(summary)


if __name__ == "__main__":
    main()