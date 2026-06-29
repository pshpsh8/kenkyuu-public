import json
from pathlib import Path
from collections import Counter


# ============================================================
# Path settings
# ============================================================


SCRIPT_DIR = Path(__file__).resolve().parent


PROJECT_ROOT = SCRIPT_DIR.parents[1]

PHASE0_DIR = PROJECT_ROOT / "phase0"

KG_PATH = PHASE0_DIR / "phase0_kg.json"
KG_WITH_CHUNKS_PATH = PHASE0_DIR / "phase0_kg_with_chunks.json"

OUTPUT_DIR = SCRIPT_DIR / "outputs"
OUTPUT_SUMMARY_PATH = OUTPUT_DIR / "kg_check_summary.json"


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


def preview_list(items, limit=5):
    """
    Return first N items for inspection.
    """
    if not isinstance(items, list):
        return []

    return items[:limit]


def collect_keys(items):
    """
    Collect all keys appearing in a list of dicts.
    """
    key_counter = Counter()

    if not isinstance(items, list):
        return {}

    for item in items:
        if isinstance(item, dict):
            for key in item.keys():
                key_counter[key] += 1

    return dict(key_counter)


def get_first_existing(obj: dict, keys: list, default=None):
    if not isinstance(obj, dict):
        return default

    for key in keys:
        value = obj.get(key)
        if value not in [None, "", [], {}]:
            return value

    return default


# ============================================================
# KG structure extraction
# ============================================================

def extract_nodes_and_edges(data):
    """
    Extract nodes and edges from possible KG formats.

    Supported examples:
        {
          "nodes": [...],
          "edges": [...]
        }

        {
          "graph": {
            "nodes": [...],
            "edges": [...]
          }
        }

        {
          "graph": {
            "nodes": [...],
            "links": [...]
          }
        }
    """

    if not isinstance(data, dict):
        return [], []

    # Direct format
    nodes = data.get("nodes")
    edges = data.get("edges")

    if isinstance(nodes, list) and isinstance(edges, list):
        return nodes, edges

    # Alternative: links
    links = data.get("links")
    if isinstance(nodes, list) and isinstance(links, list):
        return nodes, links

    # Nested graph format
    graph = data.get("graph")
    if isinstance(graph, dict):
        nodes = graph.get("nodes")
        edges = graph.get("edges")

        if isinstance(nodes, list) and isinstance(edges, list):
            return nodes, edges

        links = graph.get("links")
        if isinstance(nodes, list) and isinstance(links, list):
            return nodes, links

    return [], []


def get_node_type(node: dict):
    return get_first_existing(
        node,
        ["type", "node_type", "category", "label_type"],
        default="unknown"
    )


def get_node_label(node: dict):
    return get_first_existing(
        node,
        ["label", "name", "title", "id", "node_id"],
        default=""
    )


def get_node_id(node: dict):
    return get_first_existing(
        node,
        ["id", "node_id", "key"],
        default=""
    )


def get_edge_type(edge: dict):
    return get_first_existing(
        edge,
        ["relation", "edge_type", "type", "label"],
        default="unknown"
    )


def get_edge_source(edge: dict):
    return get_first_existing(
        edge,
        ["source", "from", "src", "source_id"],
        default=""
    )


def get_edge_target(edge: dict):
    return get_first_existing(
        edge,
        ["target", "to", "dst", "target_id"],
        default=""
    )


# ============================================================
# Field inspection
# ============================================================

CHUNK_RELATED_KEYS = [
    "chunk_id",
    "chunk_ids",
    "source_chunk",
    "source_chunk_id",
    "source_paragraph",
    "paragraph_id",
    "chapter",
    "section",
    "text"
]

EVIDENCE_RELATED_KEYS = [
    "evidence",
    "evidence_text",
    "source_text",
    "quote",
    "reason",
    "support_labels"
]


def count_items_with_any_key(items, keys):
    count = 0

    for item in items:
        if not isinstance(item, dict):
            continue

        for key in keys:
            value = item.get(key)
            if value not in [None, "", [], {}]:
                count += 1
                break

    return count


def inspect_node_samples_by_type(nodes, limit_per_type=3):
    grouped = {}

    for node in nodes:
        if not isinstance(node, dict):
            continue

        node_type = str(get_node_type(node))
        grouped.setdefault(node_type, [])

        if len(grouped[node_type]) < limit_per_type:
            grouped[node_type].append(node)

    return grouped


def inspect_edge_samples_by_type(edges, limit_per_type=3):
    grouped = {}

    for edge in edges:
        if not isinstance(edge, dict):
            continue

        edge_type = str(get_edge_type(edge))
        grouped.setdefault(edge_type, [])

        if len(grouped[edge_type]) < limit_per_type:
            grouped[edge_type].append(edge)

    return grouped


# ============================================================
# Main inspection
# ============================================================

def inspect_kg_file(path: Path):
    data = load_json(path)
    nodes, edges = extract_nodes_and_edges(data)

    node_type_counter = Counter()
    edge_type_counter = Counter()

    for node in nodes:
        if isinstance(node, dict):
            node_type_counter[str(get_node_type(node))] += 1

    for edge in edges:
        if isinstance(edge, dict):
            edge_type_counter[str(get_edge_type(edge))] += 1

    chunk_node_count = sum(
        1 for node in nodes
        if isinstance(node, dict) and str(get_node_type(node)).lower() == "chunk"
    )

    nodes_with_chunk_info = count_items_with_any_key(nodes, CHUNK_RELATED_KEYS)
    edges_with_chunk_info = count_items_with_any_key(edges, CHUNK_RELATED_KEYS)

    nodes_with_evidence_info = count_items_with_any_key(nodes, EVIDENCE_RELATED_KEYS)
    edges_with_evidence_info = count_items_with_any_key(edges, EVIDENCE_RELATED_KEYS)

    summary = {
        "file": str(path),
        "exists": path.exists(),
        "top_level_keys": list(data.keys()) if isinstance(data, dict) else [],
        "node_count": len(nodes),
        "edge_count": len(edges),

        "node_type_counts": dict(node_type_counter),
        "edge_type_counts": dict(edge_type_counter),

        "chunk_node_count": chunk_node_count,
        "nodes_with_chunk_related_fields": nodes_with_chunk_info,
        "edges_with_chunk_related_fields": edges_with_chunk_info,
        "nodes_with_evidence_related_fields": nodes_with_evidence_info,
        "edges_with_evidence_related_fields": edges_with_evidence_info,

        "node_keys": collect_keys(nodes),
        "edge_keys": collect_keys(edges),

        "node_preview": preview_list(nodes, limit=5),
        "edge_preview": preview_list(edges, limit=5),

        "node_samples_by_type": inspect_node_samples_by_type(nodes, limit_per_type=3),
        "edge_samples_by_type": inspect_edge_samples_by_type(edges, limit_per_type=3)
    }

    return summary


def build_overall_recommendation(kg_summary, kg_with_chunks_summary):
    """
    Decide which KG file should be used for KG-assisted memory enrichment.
    """

    kg_nodes = kg_summary.get("node_count", 0)
    kg_edges = kg_summary.get("edge_count", 0)

    kgc_nodes = kg_with_chunks_summary.get("node_count", 0)
    kgc_edges = kg_with_chunks_summary.get("edge_count", 0)
    kgc_chunk_nodes = kg_with_chunks_summary.get("chunk_node_count", 0)
    kgc_edges_with_evidence = kg_with_chunks_summary.get("edges_with_evidence_related_fields", 0)

    if kgc_nodes > 0 and kgc_edges > 0 and kgc_chunk_nodes > 0:
        recommended_file = "phase0_kg_with_chunks.json"
        reason = (
            "phase0_kg_with_chunks.json contains KG nodes/edges and Chunk nodes. "
            "It is more suitable for KG-assisted memory enrichment."
        )

    elif kgc_nodes > 0 and kgc_edges > 0:
        recommended_file = "phase0_kg_with_chunks.json"
        reason = (
            "phase0_kg_with_chunks.json contains usable KG nodes/edges. "
            "Although Chunk nodes were not clearly detected, it should still be checked first."
        )

    elif kg_nodes > 0 and kg_edges > 0:
        recommended_file = "phase0_kg.json"
        reason = (
            "phase0_kg.json contains usable KG nodes/edges. "
            "phase0_kg_with_chunks.json did not appear usable."
        )

    else:
        recommended_file = "manual_check_required"
        reason = (
            "No usable KG structure was detected automatically. "
            "Please manually inspect the KG JSON structure."
        )

    return {
        "recommended_kg_file_for_next_step": recommended_file,
        "reason": reason,
        "next_step": (
            "Use the recommended KG file to align Phase2 required memory "
            "with KG nodes by string matching, then attach one-hop neighbor edges as kg_context."
        ),
        "notes": {
            "kg_node_edge_available": kg_nodes > 0 and kg_edges > 0,
            "kg_with_chunks_node_edge_available": kgc_nodes > 0 and kgc_edges > 0,
            "kg_with_chunks_has_chunk_nodes": kgc_chunk_nodes > 0,
            "kg_with_chunks_edges_with_evidence": kgc_edges_with_evidence
        }
    }


def print_short_report(result):
    print("KG inspection completed.")
    print()

    for key in ["phase0_kg", "phase0_kg_with_chunks"]:
        summary = result[key]

        print(f"[{key}]")
        print(f"- file: {summary['file']}")
        print(f"- nodes: {summary['node_count']}")
        print(f"- edges: {summary['edge_count']}")
        print(f"- node types: {summary['node_type_counts']}")
        print(f"- edge types: {summary['edge_type_counts']}")
        print(f"- chunk nodes: {summary['chunk_node_count']}")
        print(f"- edges with evidence fields: {summary['edges_with_evidence_related_fields']}")
        print()

    recommendation = result["recommendation"]

    print("[Recommendation]")
    print(f"- recommended KG file: {recommendation['recommended_kg_file_for_next_step']}")
    print(f"- reason: {recommendation['reason']}")
    print(f"- next step: {recommendation['next_step']}")
    print()
    print(f"Saved summary: {OUTPUT_SUMMARY_PATH}")


def main():
    kg_summary = inspect_kg_file(KG_PATH)
    kg_with_chunks_summary = inspect_kg_file(KG_WITH_CHUNKS_PATH)

    recommendation = build_overall_recommendation(
        kg_summary=kg_summary,
        kg_with_chunks_summary=kg_with_chunks_summary
    )

    result = {
        "name": "phase0_kg_inspection_summary",
        "purpose": (
            "Inspect Phase0 KG files before KG-assisted memory enrichment."
        ),
        "phase0_kg": kg_summary,
        "phase0_kg_with_chunks": kg_with_chunks_summary,
        "recommendation": recommendation
    }

    save_json(result, OUTPUT_SUMMARY_PATH)
    print_short_report(result)


if __name__ == "__main__":
    main()