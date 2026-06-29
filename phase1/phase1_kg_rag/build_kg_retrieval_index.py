from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


# ============================================================
# Path settings
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]

DEFAULT_INPUT_PATH = PROJECT_ROOT / "phase0" / "phase0_kg_with_chunks.json"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"

DEFAULT_INDEX_PATH = DEFAULT_OUTPUT_DIR / "kg_retrieval_index.json"
DEFAULT_SUMMARY_PATH = DEFAULT_OUTPUT_DIR / "kg_retrieval_index_summary.json"


# ============================================================
# Utility functions
# ============================================================

def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def normalize_text(text: str) -> str:
    """
    Normalize text for simple matching index.
    This is NOT semantic matching.
    It is only for later exact / partial surface matching.
    """
    if text is None:
        return ""

    text = str(text)
    text = text.strip()
    text = text.lower()

    # Remove common spaces.
    text = re.sub(r"\s+", "", text)

    # Normalize some brackets and punctuation lightly.
    text = text.replace("　", "")
    text = text.replace("「", "").replace("」", "")
    text = text.replace("『", "").replace("』", "")
    text = text.replace("（", "(").replace("）", ")")

    return text


def get_node_id(node: Dict[str, Any]) -> str:
    for key in ["id", "node_id"]:
        if key in node and node[key]:
            return str(node[key])

    raise ValueError(f"Node has no id field: {node}")


def get_node_type(node: Dict[str, Any]) -> str:
    for key in ["type", "node_type", "label"]:
        if key in node and node[key]:
            return str(node[key])

    return "Unknown"


def get_node_name(node: Dict[str, Any]) -> str:
    """
    Try to extract a human-readable node name.
    For Chunk nodes, this may not exist.
    """
    for key in ["name", "label", "title", "text", "content", "summary"]:
        value = node.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def get_node_text_for_match(node: Dict[str, Any]) -> str:
    """
    Build a surface string used for later KG node matching.
    This does not do retrieval now.
    """
    candidates: List[str] = []

    for key in [
        "name",
        "label",
        "title",
        "description",
        "summary",
        "text",
        "content",
    ]:
        value = node.get(key)
        if isinstance(value, str) and value.strip():
            candidates.append(value.strip())

    # aliases may be list[str]
    aliases = node.get("aliases")
    if isinstance(aliases, list):
        for a in aliases:
            if isinstance(a, str) and a.strip():
                candidates.append(a.strip())

    # Remove duplicates while preserving order.
    seen = set()
    unique_candidates = []
    for c in candidates:
        if c not in seen:
            unique_candidates.append(c)
            seen.add(c)

    return " / ".join(unique_candidates)


def get_edge_id(edge: Dict[str, Any], idx: int) -> str:
    for key in ["id", "edge_id"]:
        if key in edge and edge[key]:
            return str(edge[key])

    return f"edge_{idx:06d}"


def get_edge_type(edge: Dict[str, Any]) -> str:
    for key in ["type", "edge_type", "relation", "label"]:
        if key in edge and edge[key]:
            return str(edge[key])

    return "unknown"


def get_edge_source_target(edge: Dict[str, Any]) -> Tuple[str, str]:
    source_keys = ["source", "source_id", "from"]
    target_keys = ["target", "target_id", "to"]

    source = None
    target = None

    for key in source_keys:
        if key in edge and edge[key]:
            source = str(edge[key])
            break

    for key in target_keys:
        if key in edge and edge[key]:
            target = str(edge[key])
            break

    if not source or not target:
        raise ValueError(f"Edge has no valid source/target: {edge}")

    return source, target


def compact_node(node: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep the original node fields, but guarantee several normalized fields.
    This makes later scripts easier to write.
    """
    node_id = get_node_id(node)
    node_type = get_node_type(node)
    node_name = get_node_name(node)
    text_for_match = get_node_text_for_match(node)

    new_node = dict(node)
    new_node["id"] = node_id
    new_node["type"] = node_type
    new_node["name_for_match"] = node_name
    new_node["text_for_match"] = text_for_match
    new_node["normalized_text_for_match"] = normalize_text(text_for_match)

    return new_node


def compact_edge(edge: Dict[str, Any], idx: int) -> Dict[str, Any]:
    """
    Keep the original edge fields, but guarantee id/type/source/target.
    """
    edge_id = get_edge_id(edge, idx)
    edge_type = get_edge_type(edge)
    source, target = get_edge_source_target(edge)

    new_edge = dict(edge)
    new_edge["id"] = edge_id
    new_edge["type"] = edge_type
    new_edge["source"] = source
    new_edge["target"] = target

    return new_edge


# ============================================================
# Main index building logic
# ============================================================

def build_kg_retrieval_index(kg_data: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    raw_nodes = kg_data.get("nodes", [])
    raw_edges = kg_data.get("edges", [])

    if not isinstance(raw_nodes, list):
        raise ValueError("Input KG JSON must contain a list field: nodes")

    if not isinstance(raw_edges, list):
        raise ValueError("Input KG JSON must contain a list field: edges")

    # ------------------------------------------------------------
    # 1. Normalize nodes
    # ------------------------------------------------------------

    nodes_by_id: Dict[str, Dict[str, Any]] = {}
    duplicate_node_ids: List[str] = []

    for node in raw_nodes:
        node_id = get_node_id(node)

        if node_id in nodes_by_id:
            duplicate_node_ids.append(node_id)

        nodes_by_id[node_id] = compact_node(node)

    # ------------------------------------------------------------
    # 2. Split content nodes and chunk nodes
    # ------------------------------------------------------------

    content_target_types = {
        "Character",
        "Organization",
        "Concept",
        "Event",
        "WorldRule",
    }

    content_nodes: List[Dict[str, Any]] = []
    chunk_nodes: List[Dict[str, Any]] = []
    chunks_by_id: Dict[str, Dict[str, Any]] = {}
    content_node_ids_by_type: Dict[str, List[str]] = defaultdict(list)

    for node_id, node in nodes_by_id.items():
        node_type = node.get("type", "Unknown")

        if node_type == "Chunk":
            chunk_nodes.append(node)
            chunks_by_id[node_id] = node

        elif node_type in content_target_types:
            content_nodes.append(node)
            content_node_ids_by_type[node_type].append(node_id)

    # ------------------------------------------------------------
    # 3. Normalize edges and build adjacency
    # ------------------------------------------------------------

    edges_by_node: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for node_id in nodes_by_id.keys():
        edges_by_node[node_id] = {
            "out": [],
            "in": [],
            "both": [],
        }

    normalized_edges: List[Dict[str, Any]] = []
    broken_edges: List[Dict[str, Any]] = []

    for idx, edge in enumerate(raw_edges):
        try:
            new_edge = compact_edge(edge, idx)
            source = new_edge["source"]
            target = new_edge["target"]

            if source not in nodes_by_id or target not in nodes_by_id:
                broken_edges.append(new_edge)
                continue

            normalized_edges.append(new_edge)

            edges_by_node[source]["out"].append(new_edge)
            edges_by_node[source]["both"].append(new_edge)

            edges_by_node[target]["in"].append(new_edge)
            edges_by_node[target]["both"].append(new_edge)

        except Exception as e:
            broken_edges.append({
                "raw_edge": edge,
                "error": str(e),
            })

    # ------------------------------------------------------------
    # 4. Build mentions indexes
    # ------------------------------------------------------------
    #
    # Expected structure:
    #   Chunk --mentions--> Character / Organization / Concept / ...
    #
    # But to be robust, we also support:
    #   Character / Organization / Concept / ... --mentions--> Chunk
    #
    # mentions_by_target:
    #   target_node_id -> list of related chunk records
    #
    # mentions_by_chunk:
    #   chunk_node_id -> list of mentioned target records
    # ------------------------------------------------------------

    mentions_by_target: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    mentions_by_chunk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    mention_edges_total = 0
    valid_mention_edges = 0
    invalid_mention_edges: List[Dict[str, Any]] = []

    for edge in normalized_edges:
        edge_type = edge.get("type", "")

        if edge_type != "mentions":
            continue

        mention_edges_total += 1

        source = edge["source"]
        target = edge["target"]

        source_type = nodes_by_id[source].get("type")
        target_type = nodes_by_id[target].get("type")

        chunk_id = None
        target_node_id = None
        direction = None

        if source_type == "Chunk" and target_type != "Chunk":
            chunk_id = source
            target_node_id = target
            direction = "chunk_to_target"

        elif target_type == "Chunk" and source_type != "Chunk":
            chunk_id = target
            target_node_id = source
            direction = "target_to_chunk"

        else:
            invalid_mention_edges.append(edge)
            continue

        valid_mention_edges += 1

        chunk_record = {
            "chunk_id": chunk_id,
            "target_node_id": target_node_id,
            "edge_id": edge["id"],
            "direction": direction,
        }

        target_record = {
            "target_node_id": target_node_id,
            "chunk_id": chunk_id,
            "edge_id": edge["id"],
            "direction": direction,
        }

        mentions_by_target[target_node_id].append(chunk_record)
        mentions_by_chunk[chunk_id].append(target_record)

    # ------------------------------------------------------------
    # 5. Build simple node name index for later KG matching
    # ------------------------------------------------------------

    node_name_index: Dict[str, List[str]] = defaultdict(list)

    for node in content_nodes:
        node_id = node["id"]

        surface_forms = []

        for key in ["name", "label", "title", "name_for_match"]:
            value = node.get(key)
            if isinstance(value, str) and value.strip():
                surface_forms.append(value.strip())

        aliases = node.get("aliases")
        if isinstance(aliases, list):
            for alias in aliases:
                if isinstance(alias, str) and alias.strip():
                    surface_forms.append(alias.strip())

        for form in surface_forms:
            normalized = normalize_text(form)
            if normalized:
                node_name_index[normalized].append(node_id)

    # Remove duplicate node ids inside each key.
    node_name_index = {
        key: sorted(set(value))
        for key, value in node_name_index.items()
    }

    # ------------------------------------------------------------
    # 6. Final index data
    # ------------------------------------------------------------

    index_data: Dict[str, Any] = {
        "nodes_by_id": nodes_by_id,
        "content_nodes": content_nodes,
        "chunk_nodes": chunk_nodes,
        "chunks_by_id": chunks_by_id,
        "edges_by_node": edges_by_node,
        "mentions_by_target": dict(mentions_by_target),
        "mentions_by_chunk": dict(mentions_by_chunk),
        "node_name_index": node_name_index,
        "content_node_ids_by_type": dict(content_node_ids_by_type),
    }

    # ------------------------------------------------------------
    # 7. Summary data
    # ------------------------------------------------------------

    node_type_counter = Counter(
        node.get("type", "Unknown")
        for node in nodes_by_id.values()
    )

    edge_type_counter = Counter(
        edge.get("type", "unknown")
        for edge in normalized_edges
    )

    content_nodes_with_mentions = [
        node_id
        for node_id in mentions_by_target.keys()
        if node_id in nodes_by_id
    ]

    chunks_with_mentions = [
        chunk_id
        for chunk_id in mentions_by_chunk.keys()
        if chunk_id in chunks_by_id
    ]

    summary_data: Dict[str, Any] = {
        "input_stats": {
            "raw_node_count": len(raw_nodes),
            "raw_edge_count": len(raw_edges),
        },
        "index_stats": {
            "node_count": len(nodes_by_id),
            "edge_count": len(normalized_edges),
            "content_node_count": len(content_nodes),
            "chunk_node_count": len(chunk_nodes),
            "chunk_count_in_chunks_by_id": len(chunks_by_id),
            "node_name_index_key_count": len(node_name_index),
        },
        "node_type_counts": dict(node_type_counter),
        "edge_type_counts": dict(edge_type_counter),
        "mentions_stats": {
            "mention_edges_total": mention_edges_total,
            "valid_mention_edges": valid_mention_edges,
            "invalid_mention_edges": len(invalid_mention_edges),
            "content_nodes_with_mentions": len(content_nodes_with_mentions),
            "chunks_with_mentions": len(chunks_with_mentions),
        },
        "quality_checks": {
            "duplicate_node_ids_count": len(duplicate_node_ids),
            "duplicate_node_ids": duplicate_node_ids[:50],
            "broken_edges_count": len(broken_edges),
            "broken_edges_sample": broken_edges[:20],
            "invalid_mention_edges_count": len(invalid_mention_edges),
            "invalid_mention_edges_sample": invalid_mention_edges[:20],
        },
        "expected_index_keys": list(index_data.keys()),
    }

    return index_data, summary_data


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build KG retrieval index for Phase1 KG-RAG."
    )

    parser.add_argument(
        "--input",
        type=str,
        default=str(DEFAULT_INPUT_PATH),
        help="Path to phase0_kg_with_chunks.json",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for KG-RAG index files.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    index_path = output_dir / "kg_retrieval_index.json"
    summary_path = output_dir / "kg_retrieval_index_summary.json"

    print("=" * 80)
    print("[KG-RAG 01] Build KG retrieval index")
    print("=" * 80)
    print(f"[Input]  {input_path}")
    print(f"[Output] {output_dir}")

    kg_data = load_json(input_path)

    index_data, summary_data = build_kg_retrieval_index(kg_data)

    save_json(index_data, index_path)
    save_json(summary_data, summary_path)

    print("-" * 80)
    print("[Done] KG retrieval index saved.")
    print(f"Index:   {index_path}")
    print(f"Summary: {summary_path}")
    print("-" * 80)

    print("[Summary]")
    print(f"node_count: {summary_data['index_stats']['node_count']}")
    print(f"edge_count: {summary_data['index_stats']['edge_count']}")
    print(f"content_node_count: {summary_data['index_stats']['content_node_count']}")
    print(f"chunk_node_count: {summary_data['index_stats']['chunk_node_count']}")
    print(f"valid_mention_edges: {summary_data['mentions_stats']['valid_mention_edges']}")
    print(f"content_nodes_with_mentions: {summary_data['mentions_stats']['content_nodes_with_mentions']}")
    print(f"chunks_with_mentions: {summary_data['mentions_stats']['chunks_with_mentions']}")

    if summary_data["quality_checks"]["broken_edges_count"] > 0:
        print("[Warning] Broken edges found. Check kg_retrieval_index_summary.json")

    if summary_data["quality_checks"]["invalid_mention_edges_count"] > 0:
        print("[Warning] Invalid mention edges found. Check kg_retrieval_index_summary.json")

    if summary_data["quality_checks"]["duplicate_node_ids_count"] > 0:
        print("[Warning] Duplicate node ids found. Check kg_retrieval_index_summary.json")

    print("=" * 80)


if __name__ == "__main__":
    main()