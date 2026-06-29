import json
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List, Optional
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent

INPUT_PATH = CURRENT_DIR.parents[1] / "phase0" / "story_bible_phase0_A_ver.json"
OUTPUT_SOURCES_PATH = CURRENT_DIR / "outputs" / "claim_sources.json"
OUTPUT_SUMMARY_PATH = CURRENT_DIR / "outputs" / "claim_sources_summary.json"

def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    return str(text).strip()


def make_source_id(prefix: str, index: int) -> str:
    return f"{prefix}_{index:04d}"


def extract_evidence_fields(evidence_item: Dict[str, Any]) -> Dict[str, str]:
    return {
        "chunk_id": normalize_text(evidence_item.get("chunk_id")),
        "chapter": normalize_text(evidence_item.get("chapter")),
        "title": normalize_text(evidence_item.get("title")),
        "text": normalize_text(evidence_item.get("text")),
    }


def make_base_source(
    source_id: str,
    category: str,
    source_kind: str,
    anchor: Optional[str],
    source_text: str,
    chapter: str,
    title: str,
    chunk_id: str,
    raw_path: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "source_id": source_id,
        "category": category,
        "source_kind": source_kind,
        "anchor": anchor,
        "source_text": source_text,
        "chapter": chapter,
        "title": title,
        "chunk_id": chunk_id,
        "raw_path": raw_path,
        "metadata": metadata or {},
    }


def extract_character_sources(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    items = data.get("characters", [])
    index = 1

    for i, char_item in enumerate(items):
        name = normalize_text(char_item.get("name"))
        evidence_list = char_item.get("evidence", [])

        if not name:
            continue

        for j, ev in enumerate(evidence_list):
            ev_fields = extract_evidence_fields(ev)
            if not ev_fields["text"]:
                continue

            source = make_base_source(
                source_id=make_source_id("char", index),
                category="character",
                source_kind="evidence_text",
                anchor=name,
                source_text=ev_fields["text"],
                chapter=ev_fields["chapter"],
                title=ev_fields["title"],
                chunk_id=ev_fields["chunk_id"],
                raw_path=f"characters[{i}].evidence[{j}]",
                metadata={
                    "anchor_type": "character",
                    "preliminary_flag": "raw_source",
                },
            )
            sources.append(source)
            index += 1

    return sources


def extract_organization_sources(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    items = data.get("organizations", [])
    index = 1

    for i, org_item in enumerate(items):
        name = normalize_text(org_item.get("name"))
        evidence_list = org_item.get("evidence", [])

        if not name or not evidence_list:
            continue

        for j, ev in enumerate(evidence_list):
            ev_fields = extract_evidence_fields(ev)
            if not ev_fields["text"]:
                continue

            source = make_base_source(
                source_id=make_source_id("org", index),
                category="organization",
                source_kind="evidence_text",
                anchor=name,
                source_text=ev_fields["text"],
                chapter=ev_fields["chapter"],
                title=ev_fields["title"],
                chunk_id=ev_fields["chunk_id"],
                raw_path=f"organizations[{i}].evidence[{j}]",
                metadata={
                    "anchor_type": "organization",
                    "preliminary_flag": "raw_source",
                },
            )
            sources.append(source)
            index += 1

    return sources


def extract_term_sources(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    items = data.get("terms", [])
    index = 1

    for i, term_item in enumerate(items):
        name = normalize_text(term_item.get("name"))
        evidence_list = term_item.get("evidence", [])

        if not name or not evidence_list:
            continue

        for j, ev in enumerate(evidence_list):
            ev_fields = extract_evidence_fields(ev)
            if not ev_fields["text"]:
                continue

            source = make_base_source(
                source_id=make_source_id("term", index),
                category="term",
                source_kind="evidence_text",
                anchor=name,
                source_text=ev_fields["text"],
                chapter=ev_fields["chapter"],
                title=ev_fields["title"],
                chunk_id=ev_fields["chunk_id"],
                raw_path=f"terms[{i}].evidence[{j}]",
                metadata={
                    "anchor_type": "term",
                    "preliminary_flag": "raw_source",
                },
            )
            sources.append(source)
            index += 1

    return sources


def collect_evidence_texts(evidence_list: List[Dict[str, Any]]) -> List[str]:
    texts = []
    for ev in evidence_list:
        text = normalize_text(ev.get("text"))
        if text:
            texts.append(text)
    return texts


def collect_first_evidence_info(evidence_list: List[Dict[str, Any]]) -> Dict[str, str]:
    for ev in evidence_list:
        ev_fields = extract_evidence_fields(ev)
        if ev_fields["text"]:
            return ev_fields
    return {
        "chunk_id": "",
        "chapter": "",
        "title": "",
        "text": "",
    }


def extract_relation_sources(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    items = data.get("relations", [])
    index = 1

    for i, rel_item in enumerate(items):
        source_entity = normalize_text(rel_item.get("source"))
        target_entity = normalize_text(rel_item.get("target"))
        relation_label = normalize_text(rel_item.get("relation"))
        evidence_list = rel_item.get("evidence", [])

        if not source_entity or not target_entity or not relation_label:
            continue

        for j, ev in enumerate(evidence_list):
            ev_fields = extract_evidence_fields(ev)
            if not ev_fields["text"]:
                continue

            source = make_base_source(
                source_id=make_source_id("rel", index),
                category="relation",
                source_kind="evidence_text",
                anchor=None,
                source_text=ev_fields["text"],
                chapter=ev_fields["chapter"],
                title=ev_fields["title"],
                chunk_id=ev_fields["chunk_id"],
                raw_path=f"relations[{i}].evidence[{j}]",
                metadata={
                    "source_entity": source_entity,
                    "target_entity": target_entity,
                    "relation_label": relation_label,
                    "anchor_type": "relation",
                    "preliminary_flag": "raw_source",
                },
            )
            sources.append(source)
            index += 1

    return sources


def extract_event_sources(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    items = data.get("events", [])
    index = 1

    for i, event_item in enumerate(items):
        description = normalize_text(event_item.get("description"))
        participants = event_item.get("participants", [])
        evidence_list = event_item.get("evidence", [])

        if not description:
            continue

        first_ev = collect_first_evidence_info(evidence_list)
        evidence_texts = collect_evidence_texts(evidence_list)

        source = make_base_source(
            source_id=make_source_id("event", index),
            category="event",
            source_kind="event_unit",
            anchor=None,
            source_text=description,
            chapter=first_ev["chapter"],
            title=first_ev["title"],
            chunk_id=first_ev["chunk_id"],
            raw_path=f"events[{i}]",
            metadata={
                "event_description": description,
                "participants": participants,
                "evidence_texts": evidence_texts,
                "preliminary_flag": "structured_source",
            },
        )
        sources.append(source)
        index += 1

    return sources


def extract_unresolved_sources(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    items = data.get("unresolved_mentions", [])
    index = 1

    for i, item in enumerate(items):
        mention = normalize_text(item.get("mention"))
        evidence_list = item.get("evidence", [])

        if not mention:
            continue

        first_ev = collect_first_evidence_info(evidence_list)
        evidence_texts = collect_evidence_texts(evidence_list)

        source = make_base_source(
            source_id=make_source_id("unres", index),
            category="unresolved",
            source_kind="unresolved_unit",
            anchor=mention,
            source_text=mention,
            chapter=first_ev["chapter"],
            title=first_ev["title"],
            chunk_id=first_ev["chunk_id"],
            raw_path=f"unresolved_mentions[{i}]",
            metadata={
                "mention": mention,
                "evidence_texts": evidence_texts,
                "preliminary_flag": "special_source",
            },
        )
        sources.append(source)
        index += 1

    return sources


def extract_world_constraint_sources(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    items = data.get("world_constraints", [])
    index = 1

    for i, item in enumerate(items):
        rule = normalize_text(item.get("rule"))
        evidence_list = item.get("evidence", [])

        if not rule:
            continue

        first_ev = collect_first_evidence_info(evidence_list)
        evidence_texts = collect_evidence_texts(evidence_list)

        source = make_base_source(
            source_id=make_source_id("rule", index),
            category="world_constraint",
            source_kind="rule_unit",
            anchor=None,
            source_text=rule,
            chapter=first_ev["chapter"],
            title=first_ev["title"],
            chunk_id=first_ev["chunk_id"],
            raw_path=f"world_constraints[{i}]",
            metadata={
                "rule_text": rule,
                "evidence_texts": evidence_texts,
                "preliminary_flag": "structured_source",
            },
        )
        sources.append(source)
        index += 1

    return sources


def build_summary(all_sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_category = Counter()
    by_source_kind = Counter()

    for src in all_sources:
        by_category[src["category"]] += 1
        by_source_kind[src["source_kind"]] += 1

    return {
        "total_sources": len(all_sources),
        "by_category": dict(by_category),
        "by_source_kind": dict(by_source_kind),
    }


def main() -> None:
    data = load_json(INPUT_PATH)

    all_sources: List[Dict[str, Any]] = []
    all_sources.extend(extract_character_sources(data))
    all_sources.extend(extract_organization_sources(data))
    all_sources.extend(extract_term_sources(data))
    all_sources.extend(extract_relation_sources(data))
    all_sources.extend(extract_event_sources(data))
    all_sources.extend(extract_unresolved_sources(data))
    all_sources.extend(extract_world_constraint_sources(data))

    summary = build_summary(all_sources)

    dump_json(OUTPUT_SOURCES_PATH, all_sources)
    dump_json(OUTPUT_SUMMARY_PATH, summary)

    print(f"Done. total_sources = {len(all_sources)}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()