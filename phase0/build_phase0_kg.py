import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# Path settings
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

STORY_BIBLE_PATH = BASE_DIR / "story_bible_phase0_A_ver.json"

OUTPUT_KG_PATH = BASE_DIR / "phase0_kg.json"
OUTPUT_KG_SUMMARY_PATH = BASE_DIR / "phase0_kg_summary.json"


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


def stable_id(prefix: str, name: str) -> str:
    """
    Generate stable ASCII id from Japanese name.
    """
    raw = str(name).strip()
    h = hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{h}"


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

    return str(value)


def normalize_evidence_text(item: dict):
    """
    Extract evidence-like text from Story Bible item.
    Return as list[str].
    """

    evidence = get_first_existing(
        item,
        [
            "evidence_text",
            "evidence",
            "text",
            "source_text",
            "quote",
            "description"
        ],
        default=None
    )

    if evidence is None:
        return []

    if isinstance(evidence, str):
        return [evidence.strip()] if evidence.strip() else []

    if isinstance(evidence, list):
        results = []
        for ev in evidence:
            text = value_to_text(ev)
            if text:
                results.append(text)
        return results

    if isinstance(evidence, dict):
        text = value_to_text(evidence)
        return [text] if text else []

    text = str(evidence).strip()
    return [text] if text else []


def get_name(item: dict, fallback_prefix: str, index: int):
    """
    Extract item name robustly.
    """

    name = get_first_existing(
        item,
        [
            "name",
            "label",
            "title",
            "term",
            "entity",
            "subject",
            "description",
            "text"
        ],
        default=None
    )

    if not name:
        name = f"{fallback_prefix}_{index:04d}"

    return str(name).strip()


def get_description(item: dict, default_description: str):
    """
    Prefer actual Story Bible description/text when available.
    """

    description = get_first_existing(
        item,
        [
            "description",
            "summary",
            "definition",
            "role",
            "text",
            "content"
        ],
        default=None
    )

    if description:
        return value_to_text(description)

    return default_description


def get_aliases(item: dict):
    aliases = get_first_existing(
        item,
        [
            "aliases",
            "alias",
            "other_names",
            "別名"
        ],
        default=[]
    )

    if aliases is None:
        return []

    if isinstance(aliases, str):
        return [aliases]

    if isinstance(aliases, list):
        return [str(x) for x in aliases if str(x).strip()]

    return []


# ============================================================
# Node / edge creation
# ============================================================

def make_node(
    node_id: str,
    node_type: str,
    name: str,
    description: str,
    source_category: str,
    source_index: int,
    source_item: dict = None
):
    source_item = source_item or {}

    node = {
        "id": node_id,
        "type": node_type,
        "name": name,
        "description": description,
        "source_category": source_category,
        "source_index": source_index,
        "aliases": get_aliases(source_item),
        "evidence_text": normalize_evidence_text(source_item)
    }

    return node


def make_edge(
    source_id: str,
    relation: str,
    target_id: str,
    node_index_by_id: dict,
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

        "evidence_text": evidence_text
    }

    if extra:
        edge.update(extra)

    return edge


def deduplicate_nodes(nodes: list):
    seen = set()
    results = []

    for node in nodes:
        node_id = node.get("id")
        if not node_id or node_id in seen:
            continue

        seen.add(node_id)
        results.append(node)

    return results


def deduplicate_edges(edges: list):
    seen = set()
    results = []

    for edge in edges:
        key = (
            edge.get("source"),
            edge.get("relation"),
            edge.get("target"),
            value_to_text(edge.get("evidence_text", []))
        )

        if key in seen:
            continue

        seen.add(key)
        results.append(edge)

    return results


# ============================================================
# Story Bible extraction helpers
# ============================================================

def get_story_bible_section(data: dict, keys: list):
    """
    Get section from possible Story Bible field names.
    """

    section = get_first_existing(data, keys, default=[])

    if isinstance(section, list):
        return section

    if isinstance(section, dict):
        nested = get_first_existing(section, ["items", "data", "list"], default=[])
        if isinstance(nested, list):
            return nested

    return []


def build_node_index(nodes: list):
    by_id = {}
    by_name = defaultdict(list)

    for node in nodes:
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


def find_node_by_name(name: str, node_index_by_name: dict, preferred_types=None):
    if not name:
        return None

    candidates = node_index_by_name.get(str(name), [])

    if not candidates:
        return None

    if preferred_types:
        for node in candidates:
            if node.get("type") in preferred_types:
                return node

    return candidates[0]


# ============================================================
# Build nodes
# ============================================================

def build_world_node():
    return make_node(
        node_id="world",
        node_type="World",
        name="StoryWorld",
        description="物語世界全体（世界観・ルールの親ノード）",
        source_category="world",
        source_index=0,
        source_item={}
    )


def build_character_nodes(characters):
    nodes = []

    for i, item in enumerate(characters):
        if not isinstance(item, dict):
            continue

        name = get_name(item, "character", i)
        node_id = stable_id("char", name)

        node = make_node(
            node_id=node_id,
            node_type="Character",
            name=name,
            description=get_description(item, "物語に登場する人物"),
            source_category="characters",
            source_index=i,
            source_item=item
        )

        nodes.append(node)

    return nodes


def build_organization_nodes(organizations):
    nodes = []

    for i, item in enumerate(organizations):
        if not isinstance(item, dict):
            continue

        name = get_name(item, "organization", i)
        node_id = stable_id("org", name)

        node = make_node(
            node_id=node_id,
            node_type="Organization",
            name=name,
            description=get_description(item, "物語内の組織・勢力"),
            source_category="organizations",
            source_index=i,
            source_item=item
        )

        nodes.append(node)

    return nodes


def build_concept_nodes(terms):
    nodes = []

    for i, item in enumerate(terms):
        if not isinstance(item, dict):
            continue

        name = get_name(item, "term", i)
        node_id = stable_id("term", name)

        node = make_node(
            node_id=node_id,
            node_type="Concept",
            name=name,
            description=get_description(item, "物語内の固有概念・用語"),
            source_category="terms",
            source_index=i,
            source_item=item
        )

        nodes.append(node)

    return nodes


def build_event_nodes(events):
    nodes = []

    for i, item in enumerate(events):
        if not isinstance(item, dict):
            continue

        name = get_first_existing(
            item,
            ["name", "title", "description", "summary", "text"],
            default=f"event_{i:04d}"
        )
        name = value_to_text(name)
        node_id = stable_id("event", name)

        node = make_node(
            node_id=node_id,
            node_type="Event",
            name=name,
            description=get_description(item, name),
            source_category="events",
            source_index=i,
            source_item=item
        )

        participants = get_first_existing(
            item,
            ["participants", "characters", "actors", "entities"],
            default=[]
        )

        if isinstance(participants, list):
            node["participants"] = [str(x) for x in participants]
        elif isinstance(participants, str):
            node["participants"] = [participants]
        else:
            node["participants"] = []

        nodes.append(node)

    return nodes


def build_world_rule_nodes(world_constraints):
    nodes = []

    for i, item in enumerate(world_constraints):
        if not isinstance(item, dict):
            continue

        name = get_first_existing(
            item,
            ["name", "title", "rule", "description", "text", "content"],
            default=f"world_rule_{i:04d}"
        )
        name = value_to_text(name)
        node_id = stable_id("rule", name)

        node = make_node(
            node_id=node_id,
            node_type="WorldRule",
            name=name,
            description=get_description(item, name),
            source_category="world_constraints",
            source_index=i,
            source_item=item
        )

        nodes.append(node)

    return nodes


# ============================================================
# Build edges
# ============================================================

def build_world_edges(nodes, node_index_by_id):
    edges = []

    for node in nodes:
        if node.get("id") == "world":
            continue

        node_type = node.get("type")

        if node_type in ["Character", "Organization", "Concept", "WorldRule"]:
            relation = "contains"
        elif node_type == "Event":
            relation = "has_event"
        else:
            relation = "contains"

        edges.append(
            make_edge(
                source_id="world",
                relation=relation,
                target_id=node["id"],
                node_index_by_id=node_index_by_id
            )
        )

    return edges


def build_event_edges(event_nodes, node_index_by_name, node_index_by_id):
    edges = []
    missing_participants = []

    for event_node in event_nodes:
        event_id = event_node["id"]
        participants = event_node.get("participants", [])

        for p in participants:
            p_node = find_node_by_name(
                p,
                node_index_by_name,
                preferred_types=["Character", "Organization", "Concept"]
            )

            if p_node:
                edges.append(
                    make_edge(
                        source_id=p_node["id"],
                        relation="participates_in",
                        target_id=event_id,
                        node_index_by_id=node_index_by_id,
                        evidence_text=event_node.get("evidence_text", [])
                    )
                )
            else:
                missing_participants.append(
                    {
                        "event_id": event_id,
                        "event_name": event_node.get("name", ""),
                        "participant": p
                    }
                )

    event_nodes_sorted = sorted(
        event_nodes,
        key=lambda x: x.get("source_index", 0)
    )

    for prev_node, next_node in zip(event_nodes_sorted, event_nodes_sorted[1:]):
        edges.append(
            make_edge(
                source_id=prev_node["id"],
                relation="next_event",
                target_id=next_node["id"],
                node_index_by_id=node_index_by_id
            )
        )

    return edges, missing_participants


def extract_relation_fields(item: dict):
    """
    Extract relation fields from various Story Bible schemas.
    """

    source_name = get_first_existing(
        item,
        ["source", "from", "subject", "head", "entity1", "source_name"],
        default=None
    )

    target_name = get_first_existing(
        item,
        ["target", "to", "object", "tail", "entity2", "target_name"],
        default=None
    )

    relation_type = get_first_existing(
        item,
        ["relation", "type", "relation_type", "predicate", "label"],
        default="related_to"
    )

    if not source_name:
        source_name = get_first_existing(
            item,
            ["character_a", "person_a", "org_a"],
            default=None
        )

    if not target_name:
        target_name = get_first_existing(
            item,
            ["character_b", "person_b", "org_b"],
            default=None
        )

    return (
        value_to_text(source_name),
        value_to_text(relation_type),
        value_to_text(target_name)
    )


def build_relation_edges(relations, node_index_by_name, node_index_by_id):
    edges = []
    missing_relations = []

    for i, item in enumerate(relations):
        if not isinstance(item, dict):
            continue

        source_name, relation_type, target_name = extract_relation_fields(item)

        source_node = find_node_by_name(
            source_name,
            node_index_by_name,
            preferred_types=["Character", "Organization", "Concept"]
        )

        target_node = find_node_by_name(
            target_name,
            node_index_by_name,
            preferred_types=["Character", "Organization", "Concept"]
        )

        if source_node and target_node:
            edges.append(
                make_edge(
                    source_id=source_node["id"],
                    relation=relation_type or "related_to",
                    target_id=target_node["id"],
                    node_index_by_id=node_index_by_id,
                    evidence_text=normalize_evidence_text(item),
                    extra={
                        "source_category": "relations",
                        "source_index": i
                    }
                )
            )
        else:
            missing_relations.append(
                {
                    "source_index": i,
                    "source_name": source_name,
                    "relation": relation_type,
                    "target_name": target_name,
                    "source_found": bool(source_node),
                    "target_found": bool(target_node),
                    "raw_item": item
                }
            )

    return edges, missing_relations


def build_world_rule_edges(world_rule_nodes, node_index_by_id):
    edges = []

    for node in world_rule_nodes:
        edges.append(
            make_edge(
                source_id="world",
                relation="constrained_by",
                target_id=node["id"],
                node_index_by_id=node_index_by_id,
                evidence_text=node.get("evidence_text", [])
            )
        )

    return edges


# ============================================================
# Summary
# ============================================================

def build_summary(nodes, edges, missing_participants, missing_relations):
    node_type_counter = Counter()
    edge_type_counter = Counter()

    for node in nodes:
        node_type_counter[node.get("type", "unknown")] += 1

    for edge in edges:
        edge_type_counter[edge.get("relation", "unknown")] += 1

    return {
        "node_count": len(nodes),
        "edge_count": len(edges),
        "node_type_counts": dict(node_type_counter),
        "edge_relation_counts": dict(edge_type_counter),
        "missing_participant_count": len(missing_participants),
        "missing_relation_count": len(missing_relations)
    }


# ============================================================
# Main builder
# ============================================================

def build_phase0_kg(story_bible: dict):
    characters = get_story_bible_section(
        story_bible,
        ["characters", "character", "人物"]
    )

    organizations = get_story_bible_section(
        story_bible,
        ["organizations", "organization", "forces", "勢力", "組織"]
    )

    terms = get_story_bible_section(
        story_bible,
        ["terms", "concepts", "settings", "固有用語", "用語"]
    )

    events = get_story_bible_section(
        story_bible,
        ["events", "event", "timeline", "イベント"]
    )

    relations = get_story_bible_section(
        story_bible,
        ["relations", "relation", "関係"]
    )

    world_constraints = get_story_bible_section(
        story_bible,
        ["world_constraints", "world_rules", "constraints", "世界観上の制約"]
    )

    # Nodes
    nodes = []
    nodes.append(build_world_node())

    character_nodes = build_character_nodes(characters)
    organization_nodes = build_organization_nodes(organizations)
    concept_nodes = build_concept_nodes(terms)
    event_nodes = build_event_nodes(events)
    world_rule_nodes = build_world_rule_nodes(world_constraints)

    nodes.extend(character_nodes)
    nodes.extend(organization_nodes)
    nodes.extend(concept_nodes)
    nodes.extend(event_nodes)
    nodes.extend(world_rule_nodes)

    nodes = deduplicate_nodes(nodes)

    node_index_by_id, node_index_by_name = build_node_index(nodes)

    # Edges
    edges = []

    edges.extend(build_world_edges(nodes, node_index_by_id))

    event_edges, missing_participants = build_event_edges(
        event_nodes=event_nodes,
        node_index_by_name=node_index_by_name,
        node_index_by_id=node_index_by_id
    )
    edges.extend(event_edges)

    relation_edges, missing_relations = build_relation_edges(
        relations=relations,
        node_index_by_name=node_index_by_name,
        node_index_by_id=node_index_by_id
    )
    edges.extend(relation_edges)

    edges.extend(
        build_world_rule_edges(
            world_rule_nodes=world_rule_nodes,
            node_index_by_id=node_index_by_id
        )
    )

    edges = deduplicate_edges(edges)

    summary = build_summary(
        nodes=nodes,
        edges=edges,
        missing_participants=missing_participants,
        missing_relations=missing_relations
    )

    kg_data = {
        "nodes": nodes,
        "edges": edges
    }

    kg_summary = {
        "name": "phase0_kg",
        "source_file": str(STORY_BIBLE_PATH),
        "description": (
            "Enhanced base Knowledge Graph built from Phase0 Story Bible. "
            "Nodes and edges include readable names, types, source indices, and evidence text "
            "for later KG-assisted memory enrichment."
        ),
        "missing_participants": missing_participants,
        "missing_relations": missing_relations,
        "summary": summary
    }

    return kg_data, kg_summary


# ============================================================
# Main
# ============================================================

def main():
    story_bible = load_json(STORY_BIBLE_PATH)

    kg_data, kg_summary = build_phase0_kg(story_bible)

    save_json(kg_data, OUTPUT_KG_PATH)
    save_json(kg_summary, OUTPUT_KG_SUMMARY_PATH)

    summary = kg_summary["summary"]

    print("Phase0 enhanced KG has been built.")
    print(f"- KG data: {OUTPUT_KG_PATH}")
    print(f"- KG summary: {OUTPUT_KG_SUMMARY_PATH}")
    print(f"- Nodes: {summary['node_count']}")
    print(f"- Edges: {summary['edge_count']}")
    print(f"- Node types: {summary['node_type_counts']}")
    print(f"- Edge relations: {summary['edge_relation_counts']}")
    print(f"- Missing participants: {summary['missing_participant_count']}")
    print(f"- Missing relations: {summary['missing_relation_count']}")


if __name__ == "__main__":
    main()