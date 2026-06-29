import json
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# Path settings
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_KG_PATH = BASE_DIR / "phase0_kg.json"
INPUT_CHUNKS_PATH = BASE_DIR / "phase0_paragraph_chunks.json"

OUTPUT_KG_WITH_CHUNKS_PATH = BASE_DIR / "phase0_kg_with_chunks.json"
OUTPUT_KG_WITH_CHUNKS_SUMMARY_PATH = BASE_DIR / "phase0_kg_with_chunks_summary.json"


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


def get_first_existing(obj: dict, keys: list, default=None):
    if not isinstance(obj, dict):
        return default

    for key in keys:
        value = obj.get(key)
        if is_non_empty(value):
            return value

    return default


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


def normalize_text_for_match(text):
    """
    Light normalization for Japanese string matching.
    """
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
    }

    for src, tgt in replacements.items():
        text = text.replace(src, tgt)

    return text.strip()


def contains_text(haystack: str, needle: str):
    """
    Return True if needle appears in haystack after light normalization.
    """
    if not haystack or not needle:
        return False

    h = normalize_text_for_match(haystack)
    n = normalize_text_for_match(needle)

    if not h or not n:
        return False

    return n in h


def truncate_text(text, max_len=120):
    if not text:
        return ""

    text = str(text)

    if len(text) <= max_len:
        return text

    return text[:max_len] + "..."


# ============================================================
# KG helpers
# ============================================================

def extract_nodes_and_edges(kg_data):
    """
    Supports pure KG:
        {"nodes": [], "edges": []}

    Also supports old format if needed:
        {"meta": {...}, "nodes": [], "edges": []}
    """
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
    by_name = defaultdict(list)

    for node in nodes:
        if not isinstance(node, dict):
            continue

        node_id = node.get("id")
        name = node.get("name")

        if node_id:
            by_id[node_id] = node

        if name:
            by_name[str(name)].append(node)

        for alias in node.get("aliases", []):
            if alias:
                by_name[str(alias)].append(node)

    return by_id, by_name


def deduplicate_nodes(nodes):
    seen = set()
    results = []

    for node in nodes:
        if not isinstance(node, dict):
            continue

        node_id = node.get("id")
        if not node_id:
            continue

        if node_id in seen:
            continue

        seen.add(node_id)
        results.append(node)

    return results


def edge_key(edge):
    """
    Deduplicate edges by source / relation / target / match_text.
    Evidence text is not included in the key to avoid duplicate explosion.
    """
    return (
        edge.get("source", ""),
        edge.get("relation", ""),
        edge.get("target", ""),
        value_to_text(edge.get("match_text", ""))
    )


def deduplicate_edges(edges):
    seen = set()
    results = []

    for edge in edges:
        if not isinstance(edge, dict):
            continue

        key = edge_key(edge)

        if key in seen:
            continue

        seen.add(key)
        results.append(edge)

    return results


# ============================================================
# Chunk helpers
# ============================================================

def get_chunk_id(chunk: dict, index: int):
    chunk_id = get_first_existing(
        chunk,
        ["chunk_id", "id", "paragraph_id", "pid"],
        default=None
    )

    if not chunk_id:
        chunk_id = f"pchunk_{index:06d}"

    return str(chunk_id)


def get_chunk_text(chunk: dict):
    return value_to_text(
        get_first_existing(
            chunk,
            ["text", "content", "paragraph", "body"],
            default=""
        )
    )


def get_chunk_chapter(chunk: dict):
    return value_to_text(
        get_first_existing(
            chunk,
            ["chapter", "chapter_title", "chapter_name"],
            default=""
        )
    )


def get_chunk_section(chunk: dict):
    return value_to_text(
        get_first_existing(
            chunk,
            ["section", "title", "subtitle"],
            default=""
        )
    )


def make_chunk_node(chunk: dict, index: int):
    chunk_id = get_chunk_id(chunk, index)
    node_id = f"chunk_{chunk_id}"

    text = get_chunk_text(chunk)
    chapter = get_chunk_chapter(chunk)
    section = get_chunk_section(chunk)

    node = {
        "id": node_id,
        "type": "Chunk",
        "name": chunk_id,
        "chunk_id": chunk_id,
        "chapter": chapter,
        "section": section,
        "text": text
    }

    return node


# ============================================================
# Edge creation
# ============================================================

def make_edge(
    source_id: str,
    relation: str,
    target_id: str,
    node_index_by_id: dict,
    match_text: str = "",
    evidence_text=None,
    extra: dict = None
):
    source_node = node_index_by_id.get(source_id, {})
    target_node = node_index_by_id.get(target_id, {})

    if evidence_text is None:
        evidence_text = []

    if isinstance(evidence_text, str):
        evidence_text = [evidence_text]

    edge = {
        "source": source_id,
        "source_name": source_node.get("name", ""),
        "source_type": source_node.get("type", "unknown"),

        "relation": relation,

        "target": target_id,
        "target_name": target_node.get("name", ""),
        "target_type": target_node.get("type", "unknown"),

        "match_text": match_text,
        "evidence_text": evidence_text
    }

    if extra:
        edge.update(extra)

    return edge


# ============================================================
# Mention / describe matching
# ============================================================

MENTION_TARGET_TYPES = {
    "Character",
    "Organization",
    "Concept"
}

EVENT_TARGET_TYPE = "Event"


def is_valid_mention_name(name: str):
    """
    Avoid matching extremely short or generic names.
    Japanese names can be short, but one-character matches are too risky.
    """
    if not name:
        return False

    name = str(name).strip()

    if len(name) <= 1:
        return False

    generic_names = {
        "世界",
        "物語",
        "人物",
        "組織",
        "用語",
        "事件",
        "ルール",
        "StoryWorld"
    }

    if name in generic_names:
        return False

    return True


def collect_mention_target_nodes(nodes):
    """
    Collect Character / Organization / Concept nodes as mention targets.
    """
    targets = []

    for node in nodes:
        if not isinstance(node, dict):
            continue

        node_type = node.get("type")
        name = node.get("name")

        if node_type not in MENTION_TARGET_TYPES:
            continue

        if not is_valid_mention_name(name):
            continue

        targets.append(node)

    # Longer names first to reduce ambiguity in later inspection.
    targets.sort(key=lambda x: len(str(x.get("name", ""))), reverse=True)

    return targets


def collect_event_nodes(nodes):
    events = []

    for node in nodes:
        if not isinstance(node, dict):
            continue

        if node.get("type") == EVENT_TARGET_TYPE:
            events.append(node)

    return events


def evidence_matches_chunk(event_node: dict, chunk_text: str):
    """
    Event names are often long summaries, so exact name matching can be weak.
    This function checks whether event evidence_text appears in chunk text.
    """
    evidence_list = event_node.get("evidence_text", [])

    if isinstance(evidence_list, str):
        evidence_list = [evidence_list]

    for ev in evidence_list:
        ev_text = value_to_text(ev)

        if not ev_text:
            continue

        # If whole evidence text appears in chunk.
        if contains_text(chunk_text, ev_text):
            return ev_text

        # If evidence is long, check meaningful prefix.
        normalized = normalize_text_for_match(ev_text)
        if len(normalized) >= 20:
            prefix = normalized[:20]
            if prefix and prefix in normalize_text_for_match(chunk_text):
                return ev_text

    return ""


def build_mentions_edges(chunk_nodes, target_nodes, node_index_by_id):
    edges = []
    stats_by_type = Counter()

    for chunk_node in chunk_nodes:
        chunk_text = chunk_node.get("text", "")

        if not chunk_text:
            continue

        for target_node in target_nodes:
            target_name = target_node.get("name", "")

            if contains_text(chunk_text, target_name):
                edge = make_edge(
                    source_id=chunk_node["id"],
                    relation="mentions",
                    target_id=target_node["id"],
                    node_index_by_id=node_index_by_id,
                    match_text=target_name,
                    evidence_text=[truncate_text(chunk_text, 200)]
                )
                edges.append(edge)
                stats_by_type[target_node.get("type", "unknown")] += 1

    return edges, stats_by_type


def build_event_describes_edges(chunk_nodes, event_nodes, node_index_by_id):
    edges = []
    match_stats = Counter()

    for chunk_node in chunk_nodes:
        chunk_text = chunk_node.get("text", "")
        chunk_section = chunk_node.get("section", "")

        combined_text = f"{chunk_section}\n{chunk_text}"

        if not combined_text.strip():
            continue

        for event_node in event_nodes:
            event_name = event_node.get("name", "")

            match_text = ""

            # Exact / normalized event name match.
            if event_name and contains_text(combined_text, event_name):
                match_text = event_name
                match_stats["event_name_match"] += 1

            else:
                evidence_match = evidence_matches_chunk(event_node, combined_text)
                if evidence_match:
                    match_text = evidence_match
                    match_stats["event_evidence_match"] += 1

            if match_text:
                edge = make_edge(
                    source_id=chunk_node["id"],
                    relation="describes",
                    target_id=event_node["id"],
                    node_index_by_id=node_index_by_id,
                    match_text=truncate_text(match_text, 120),
                    evidence_text=[truncate_text(chunk_text, 200)]
                )
                edges.append(edge)

    return edges, match_stats


# ============================================================
# Summary
# ============================================================

def build_summary(
    base_nodes,
    base_edges,
    chunk_nodes,
    mention_edges,
    describe_edges,
    mention_stats_by_type,
    event_describe_match_stats,
    final_nodes,
    final_edges
):
    node_type_counter = Counter()
    edge_relation_counter = Counter()

    for node in final_nodes:
        node_type_counter[node.get("type", "unknown")] += 1

    for edge in final_edges:
        edge_relation_counter[edge.get("relation", "unknown")] += 1

    summary = {
        "base_node_count": len(base_nodes),
        "base_edge_count": len(base_edges),

        "chunk_node_count": len(chunk_nodes),
        "mention_edge_count": len(mention_edges),
        "describe_edge_count": len(describe_edges),

        "final_node_count": len(final_nodes),
        "final_edge_count": len(final_edges),

        "final_node_type_counts": dict(node_type_counter),
        "final_edge_relation_counts": dict(edge_relation_counter),

        "mention_edge_counts_by_target_type": dict(mention_stats_by_type),
        "event_describe_match_stats": dict(event_describe_match_stats),

        "added_edge_count": len(mention_edges) + len(describe_edges)
    }

    return summary


# ============================================================
# Main builder
# ============================================================

def build_kg_with_chunks(base_kg: dict, chunks: list):
    base_nodes, base_edges = extract_nodes_and_edges(base_kg)

    base_nodes = deduplicate_nodes(base_nodes)
    base_edges = deduplicate_edges(base_edges)

    # Build chunk nodes
    chunk_nodes = []

    for i, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            continue

        node = make_chunk_node(chunk, i)

        if not node.get("text"):
            continue

        chunk_nodes.append(node)

    # Combine nodes first, then build index so Chunk nodes can be used as edge source.
    all_nodes = deduplicate_nodes(base_nodes + chunk_nodes)
    node_index_by_id, _ = build_node_index(all_nodes)

    mention_target_nodes = collect_mention_target_nodes(base_nodes)
    event_nodes = collect_event_nodes(base_nodes)

    mention_edges, mention_stats_by_type = build_mentions_edges(
        chunk_nodes=chunk_nodes,
        target_nodes=mention_target_nodes,
        node_index_by_id=node_index_by_id
    )

    describe_edges, event_describe_match_stats = build_event_describes_edges(
        chunk_nodes=chunk_nodes,
        event_nodes=event_nodes,
        node_index_by_id=node_index_by_id
    )

    all_edges = deduplicate_edges(base_edges + mention_edges + describe_edges)

    summary = build_summary(
        base_nodes=base_nodes,
        base_edges=base_edges,
        chunk_nodes=chunk_nodes,
        mention_edges=deduplicate_edges(mention_edges),
        describe_edges=deduplicate_edges(describe_edges),
        mention_stats_by_type=mention_stats_by_type,
        event_describe_match_stats=event_describe_match_stats,
        final_nodes=all_nodes,
        final_edges=all_edges
    )

    kg_with_chunks_data = {
        "nodes": all_nodes,
        "edges": all_edges
    }

    kg_with_chunks_summary = {
        "name": "phase0_kg_with_chunks",
        "source_kg_file": str(INPUT_KG_PATH),
        "source_chunks_file": str(INPUT_CHUNKS_PATH),
        "description": (
            "Phase0 KG enriched with paragraph chunk nodes and mention / describe edges. "
            "Chunk nodes are connected to Character / Organization / Concept nodes through mentions edges, "
            "and to Event nodes through describes edges when event names or evidence text match chunk text."
        ),
        "mention_target_types": sorted(list(MENTION_TARGET_TYPES)),
        "event_relation": "describes",
        "summary": summary
    }

    return kg_with_chunks_data, kg_with_chunks_summary


# ============================================================
# Validation / reporting
# ============================================================

def validate_outputs(summary):
    print()
    print("Validation:")
    print(f"- Base nodes: {summary['base_node_count']}")
    print(f"- Base edges: {summary['base_edge_count']}")
    print(f"- Chunk nodes: {summary['chunk_node_count']}")
    print(f"- Mention edges: {summary['mention_edge_count']}")
    print(f"- Describe edges: {summary['describe_edge_count']}")
    print(f"- Final nodes: {summary['final_node_count']}")
    print(f"- Final edges: {summary['final_edge_count']}")
    print(f"- Mention by target type: {summary['mention_edge_counts_by_target_type']}")
    print(f"- Event describe match stats: {summary['event_describe_match_stats']}")

    if summary["chunk_node_count"] == 0:
        print("WARNING: No chunk nodes were created.")

    if summary["mention_edge_count"] == 0:
        print("WARNING: No mention edges were created.")

    if summary["describe_edge_count"] == 0:
        print("WARNING: No describe edges were created.")


# ============================================================
# Main
# ============================================================

def main():
    base_kg = load_json(INPUT_KG_PATH)
    chunks = load_json(INPUT_CHUNKS_PATH)

    if not isinstance(chunks, list):
        raise ValueError("Input chunks file must be a list.")

    kg_with_chunks_data, kg_with_chunks_summary = build_kg_with_chunks(
        base_kg=base_kg,
        chunks=chunks
    )

    save_json(kg_with_chunks_data, OUTPUT_KG_WITH_CHUNKS_PATH)
    save_json(kg_with_chunks_summary, OUTPUT_KG_WITH_CHUNKS_SUMMARY_PATH)

    summary = kg_with_chunks_summary["summary"]

    print("Phase0 KG with chunks has been built.")
    print(f"- KG with chunks data: {OUTPUT_KG_WITH_CHUNKS_PATH}")
    print(f"- KG with chunks summary: {OUTPUT_KG_WITH_CHUNKS_SUMMARY_PATH}")

    validate_outputs(summary)


if __name__ == "__main__":
    main()