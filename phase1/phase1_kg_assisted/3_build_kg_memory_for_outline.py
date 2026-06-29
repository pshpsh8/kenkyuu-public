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

INPUT_ALIGNMENT_PATH = (
    SCRIPT_DIR
    / "outputs"
    / "phase1_memory_kg_alignment.json"
)

INPUT_KG_PATH = PROJECT_ROOT / "phase0" / "phase0_kg_with_chunks.json"

OUTPUT_DIR = SCRIPT_DIR / "outputs"

OUTPUT_KG_ASSISTED_MEMORY_PATH = OUTPUT_DIR / "phase1_kg_memory_for_outline.json"
OUTPUT_SUMMARY_PATH = OUTPUT_DIR / "phase1_kg_memory_summary.json"


# ============================================================
# KG context policy
# ============================================================

MAX_NEIGHBOR_EDGES_PER_MEMORY = 20
MAX_RELATED_CHUNKS_PER_MEMORY = 8
MAX_RELATED_ITEMS_PER_TYPE = 12

CHUNK_TEXT_PREVIEW_LEN = 180

USE_EDGE_RELATIONS = {
    "contains",
    "has_event",
    "participates_in",
    "next_event",
    "ally",
    "adversary",
    "authority",
    "target",
    "constrained_by",
    "mentions",
    "describes"
}

CHUNK_RELATIONS = {
    "mentions",
    "describes"
}

CONTENT_NODE_TYPES = {
    "Character",
    "Organization",
    "Concept",
    "Event",
    "WorldRule"
}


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


def truncate_text(text, max_len=180):
    text = value_to_text(text)

    if len(text) <= max_len:
        return text

    return text[:max_len] + "..."


def unique_list(items):
    seen = set()
    results = []

    for item in items:
        if item in seen:
            continue

        seen.add(item)
        results.append(item)

    return results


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


def build_node_index(nodes):
    by_id = {}

    for node in nodes:
        if not isinstance(node, dict):
            continue

        node_id = node.get("id")
        if node_id:
            by_id[node_id] = node

    return by_id


def build_edge_index(edges):
    """
    Build undirected neighbor index.
    For each node_id, collect edges where it appears as source or target.
    """

    by_node_id = defaultdict(list)

    for edge in edges:
        if not isinstance(edge, dict):
            continue

        relation = edge.get("relation", "")

        if USE_EDGE_RELATIONS and relation not in USE_EDGE_RELATIONS:
            continue

        source = edge.get("source")
        target = edge.get("target")

        if source:
            by_node_id[source].append(edge)

        if target:
            by_node_id[target].append(edge)

    return by_node_id


def get_other_node_id(edge, node_id):
    source = edge.get("source")
    target = edge.get("target")

    if source == node_id:
        return target

    if target == node_id:
        return source

    return None


def make_node_record(node):
    return {
        "node_id": node.get("id", ""),
        "node_name": node.get("name", ""),
        "node_type": node.get("type", "unknown"),
        "description": node.get("description", "")
    }


def make_edge_record(edge):
    return {
        "source": edge.get("source", ""),
        "source_name": edge.get("source_name", ""),
        "source_type": edge.get("source_type", "unknown"),

        "relation": edge.get("relation", ""),

        "target": edge.get("target", ""),
        "target_name": edge.get("target_name", ""),
        "target_type": edge.get("target_type", "unknown"),

        "match_text": edge.get("match_text", ""),
        "evidence_text": edge.get("evidence_text", [])
    }


def make_chunk_record(chunk_node, edge):
    return {
        "chunk_node_id": chunk_node.get("id", ""),
        "chunk_id": chunk_node.get("chunk_id", chunk_node.get("name", "")),
        "chapter": chunk_node.get("chapter", ""),
        "section": chunk_node.get("section", ""),
        "relation": edge.get("relation", ""),
        "matched_node": (
            edge.get("target_name", "")
            if edge.get("source_type") == "Chunk"
            else edge.get("source_name", "")
        ),
        "match_text": edge.get("match_text", ""),
        "text_preview": truncate_text(chunk_node.get("text", ""), CHUNK_TEXT_PREVIEW_LEN)
    }


# ============================================================
# Alignment helpers
# ============================================================

def build_alignment_index(alignment_items):
    by_memory_id = {}

    for item in alignment_items:
        if not isinstance(item, dict):
            continue

        memory_id = item.get("memory_id")
        if memory_id:
            by_memory_id[memory_id] = item

    return by_memory_id


def get_matched_node_ids(alignment_item):
    node_ids = []

    for node in alignment_item.get("matched_nodes", []):
        node_id = node.get("node_id")
        if node_id:
            node_ids.append(node_id)

    return unique_list(node_ids)


# ============================================================
# KG context construction
# ============================================================

def add_related_node_by_type(related, node):
    node_type = node.get("type", "unknown")
    node_name = node.get("name", "")

    if not node_name:
        return

    if node_type == "Character":
        related["related_characters"].append(node_name)
    elif node_type == "Organization":
        related["related_organizations"].append(node_name)
    elif node_type == "Concept":
        related["related_terms"].append(node_name)
    elif node_type == "Event":
        related["related_events"].append(node_name)
    elif node_type == "WorldRule":
        related["related_world_rules"].append(node_name)


def collect_kg_context_for_memory(
    memory_item,
    alignment_item,
    node_index,
    edge_index
):
    matched_node_ids = get_matched_node_ids(alignment_item)

    matched_nodes = []
    neighbor_edges = []
    related_chunks = []

    related = {
        "related_characters": [],
        "related_organizations": [],
        "related_terms": [],
        "related_events": [],
        "related_world_rules": []
    }

    seen_edge_keys = set()
    seen_chunk_ids = set()

    for node_id in matched_node_ids:
        node = node_index.get(node_id)
        if not node:
            continue

        matched_nodes.append(make_node_record(node))
        add_related_node_by_type(related, node)

        candidate_edges = edge_index.get(node_id, [])

        for edge in candidate_edges:
            relation = edge.get("relation", "")

            edge_record = make_edge_record(edge)
            edge_key = (
                edge_record["source"],
                edge_record["relation"],
                edge_record["target"],
                value_to_text(edge_record.get("match_text", ""))
            )

            if edge_key not in seen_edge_keys:
                seen_edge_keys.add(edge_key)
                neighbor_edges.append(edge_record)

            other_node_id = get_other_node_id(edge, node_id)
            other_node = node_index.get(other_node_id)

            if other_node:
                other_type = other_node.get("type")

                if other_type in CONTENT_NODE_TYPES:
                    add_related_node_by_type(related, other_node)

                if other_type == "Chunk" and relation in CHUNK_RELATIONS:
                    chunk_id = other_node.get("id")
                    if chunk_id and chunk_id not in seen_chunk_ids:
                        seen_chunk_ids.add(chunk_id)
                        related_chunks.append(
                            make_chunk_record(
                                chunk_node=other_node,
                                edge=edge
                            )
                        )

            # If the current node itself is Chunk, collect it.
            if node.get("type") == "Chunk" and relation in CHUNK_RELATIONS:
                chunk_id = node.get("id")
                if chunk_id and chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(chunk_id)
                    related_chunks.append(
                        make_chunk_record(
                            chunk_node=node,
                            edge=edge
                        )
                    )

    # Deduplicate related name lists.
    for key in related:
        related[key] = unique_list(related[key])[:MAX_RELATED_ITEMS_PER_TYPE]

    neighbor_edges = neighbor_edges[:MAX_NEIGHBOR_EDGES_PER_MEMORY]
    related_chunks = related_chunks[:MAX_RELATED_CHUNKS_PER_MEMORY]

    kg_context_available = bool(matched_nodes)

    kg_context = {
        "kg_context_available": kg_context_available,
        "matched_nodes": matched_nodes,
        "neighbor_edges": neighbor_edges,

        "related_characters": related["related_characters"],
        "related_organizations": related["related_organizations"],
        "related_terms": related["related_terms"],
        "related_events": related["related_events"],
        "related_world_rules": related["related_world_rules"],
        "related_chunks": related_chunks
    }

    return kg_context


def build_kg_assisted_memory(memory_items, alignment_items, kg_nodes, kg_edges):
    node_index = build_node_index(kg_nodes)
    edge_index = build_edge_index(kg_edges)
    alignment_index = build_alignment_index(alignment_items)

    kg_assisted_items = []

    for memory_item in memory_items:
        if not isinstance(memory_item, dict):
            continue

        memory_id = memory_item.get("memory_id", "")
        alignment_item = alignment_index.get(memory_id, {})

        kg_context = collect_kg_context_for_memory(
            memory_item=memory_item,
            alignment_item=alignment_item,
            node_index=node_index,
            edge_index=edge_index
        )

        output_item = dict(memory_item)
        output_item["kg_context"] = kg_context

        kg_assisted_items.append(output_item)

    return kg_assisted_items


# ============================================================
# Summary
# ============================================================

def build_summary(kg_assisted_items):
    total_items = len(kg_assisted_items)

    context_available_count = 0
    item_type_counter = Counter()
    item_type_context_counter = Counter()
    memory_strength_counter = Counter()

    matched_node_type_counter = Counter()
    neighbor_edge_relation_counter = Counter()

    related_chunk_count_distribution = Counter()
    neighbor_edge_count_distribution = Counter()

    item_type_breakdown = defaultdict(lambda: {
        "total": 0,
        "kg_context_available": 0,
        "avg_neighbor_edges": 0,
        "avg_related_chunks": 0
    })

    temp_edge_counts_by_type = defaultdict(list)
    temp_chunk_counts_by_type = defaultdict(list)

    no_chunk_examples = []

    for item in kg_assisted_items:
        item_type = item.get("item_type", "unknown")
        memory_strength = item.get("memory_strength", "unknown")
        kg_context = item.get("kg_context", {})

        item_type_counter[item_type] += 1
        memory_strength_counter[memory_strength] += 1

        context_available = kg_context.get("kg_context_available", False)

        if context_available:
            context_available_count += 1
            item_type_context_counter[item_type] += 1

        matched_nodes = kg_context.get("matched_nodes", [])
        neighbor_edges = kg_context.get("neighbor_edges", [])
        related_chunks = kg_context.get("related_chunks", [])

        for node in matched_nodes:
            matched_node_type_counter[node.get("node_type", "unknown")] += 1

        for edge in neighbor_edges:
            neighbor_edge_relation_counter[edge.get("relation", "unknown")] += 1

        neighbor_edge_count_distribution[str(len(neighbor_edges))] += 1
        related_chunk_count_distribution[str(len(related_chunks))] += 1

        item_type_breakdown[item_type]["total"] += 1
        if context_available:
            item_type_breakdown[item_type]["kg_context_available"] += 1

        temp_edge_counts_by_type[item_type].append(len(neighbor_edges))
        temp_chunk_counts_by_type[item_type].append(len(related_chunks))

        if len(related_chunks) == 0 and len(no_chunk_examples) < 20:
            no_chunk_examples.append({
                "memory_id": item.get("memory_id", ""),
                "item_type": item_type,
                "memory_text": item.get("memory_text", "")
            })

    for item_type in item_type_breakdown:
        edge_counts = temp_edge_counts_by_type[item_type]
        chunk_counts = temp_chunk_counts_by_type[item_type]

        item_type_breakdown[item_type]["avg_neighbor_edges"] = round(
            sum(edge_counts) / len(edge_counts), 4
        ) if edge_counts else 0.0

        item_type_breakdown[item_type]["avg_related_chunks"] = round(
            sum(chunk_counts) / len(chunk_counts), 4
        ) if chunk_counts else 0.0

    summary = {
        "name": "phase1_kg_assisted_memory_summary",
        "source_memory_file": str(INPUT_MEMORY_PATH),
        "source_alignment_file": str(INPUT_ALIGNMENT_PATH),
        "source_kg_file": str(INPUT_KG_PATH),
        "description": (
            "KG-assisted memory for Phase2 outline generation. "
            "This file keeps the original Phase2 required memory fields and attaches kg_context "
            "based on matched KG nodes, one-hop neighbor edges, and related chunk mentions."
        ),

        "total_items": total_items,
        "kg_context_available_count": context_available_count,
        "kg_context_available_rate": round(context_available_count / total_items, 4)
        if total_items else 0.0,

        "memory_strength_counts": dict(memory_strength_counter),
        "item_type_counts": dict(item_type_counter),
        "item_type_context_counts": dict(item_type_context_counter),
        "item_type_breakdown": dict(item_type_breakdown),

        "matched_node_type_counts": dict(matched_node_type_counter),
        "neighbor_edge_relation_counts": dict(neighbor_edge_relation_counter),

        "neighbor_edge_count_distribution": dict(neighbor_edge_count_distribution),
        "related_chunk_count_distribution": dict(related_chunk_count_distribution),

        "no_related_chunk_examples": no_chunk_examples,

        "kg_context_policy": {
            "max_neighbor_edges_per_memory": MAX_NEIGHBOR_EDGES_PER_MEMORY,
            "max_related_chunks_per_memory": MAX_RELATED_CHUNKS_PER_MEMORY,
            "max_related_items_per_type": MAX_RELATED_ITEMS_PER_TYPE,
            "used_edge_relations": sorted(list(USE_EDGE_RELATIONS)),
            "chunk_relations": sorted(list(CHUNK_RELATIONS)),
            "note": (
                "KG context is added as auxiliary information. "
                "It does not change Phase1 judgement status or memory strength."
            )
        }
    }

    return summary


# ============================================================
# Validation / report
# ============================================================

def print_report(summary):
    print("KG-assisted memory for outline has been built.")
    print()
    print("Input:")
    print(f"- Memory: {INPUT_MEMORY_PATH}")
    print(f"- Alignment: {INPUT_ALIGNMENT_PATH}")
    print(f"- KG: {INPUT_KG_PATH}")
    print()
    print("Output:")
    print(f"- KG-assisted memory: {OUTPUT_KG_ASSISTED_MEMORY_PATH}")
    print(f"- Summary: {OUTPUT_SUMMARY_PATH}")
    print()
    print("Validation:")
    print(f"- Total items: {summary['total_items']}")
    print(f"- KG context available: {summary['kg_context_available_count']}")
    print(f"- KG context available rate: {summary['kg_context_available_rate']}")
    print(f"- Item type counts: {summary['item_type_counts']}")
    print(f"- Matched node type counts: {summary['matched_node_type_counts']}")
    print(f"- Neighbor edge relation counts: {summary['neighbor_edge_relation_counts']}")
    print(f"- Related chunk count distribution: {summary['related_chunk_count_distribution']}")


# ============================================================
# Main
# ============================================================

def main():
    memory_items = load_json(INPUT_MEMORY_PATH)
    alignment_items = load_json(INPUT_ALIGNMENT_PATH)
    kg_data = load_json(INPUT_KG_PATH)

    if not isinstance(memory_items, list):
        raise ValueError("Input memory file must be a list.")

    if not isinstance(alignment_items, list):
        raise ValueError("Input alignment file must be a list.")

    kg_nodes, kg_edges = extract_nodes_and_edges(kg_data)

    if not kg_nodes:
        raise ValueError("No KG nodes found.")

    if not kg_edges:
        raise ValueError("No KG edges found.")

    kg_assisted_items = build_kg_assisted_memory(
        memory_items=memory_items,
        alignment_items=alignment_items,
        kg_nodes=kg_nodes,
        kg_edges=kg_edges
    )

    summary = build_summary(kg_assisted_items)

    save_json(kg_assisted_items, OUTPUT_KG_ASSISTED_MEMORY_PATH)
    save_json(summary, OUTPUT_SUMMARY_PATH)

    print_report(summary)


if __name__ == "__main__":
    main()