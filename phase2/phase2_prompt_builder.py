import json
from pathlib import Path
from collections import Counter

from phase2_config import (
    STORY_BIBLE_PATH,
    REQUIRED_MEMORY_PATH,
    PROMPT_DIR,
    EXPERIMENTS,
    ensure_output_dirs,
    PHASE2_INPUT_NOTE,
)


# =========================
# Basic utilities
# =========================

def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_memory_list(data):
    """
    Normalize Phase1 memory file format.

    Supported formats:
    1. {"count": ..., "memory": [...]}
    2. [...]
    """
    if isinstance(data, dict) and "memory" in data:
        return data["memory"]

    if isinstance(data, list):
        return data

    raise ValueError("Unknown memory file format. Expected dict with 'memory' or list.")


def truncate_text(text, max_chars=300):
    if text is None:
        return ""

    text = str(text).strip()

    if len(text) <= max_chars:
        return text

    return text[:max_chars] + "..."


# =========================
# Memory processing
# =========================

def filter_out_unresolved_memory(memory_items):
    """
    Phase2 does not use unresolved memory in this experiment.

    - unresolved_mentions are excluded from the prompt.
    - unresolved-derived memory is excluded from strong/weak memory input.
    - unresolved handling is prepared separately for Phase3 as optional context.
    """
    filtered = []
    removed = []

    for item in memory_items:
        item_type = item.get("item_type")
        memory_text = str(item.get("memory_text", ""))
        memory_id = item.get("memory_id", "")

        is_unresolved = (
            item_type == "unresolved"
            or "unresolved" in str(item.get("outline_usage", "")).lower()
            or "unresolved" in str(item.get("memory_strength", "")).lower()
            or "manual-added unresolved" in memory_text.lower()
        )

        if is_unresolved:
            removed.append(memory_id)
        else:
            filtered.append(item)

    return filtered, removed


def split_memory_by_strength(memory_items):
    strong_memory = []
    weak_memory = []

    for item in memory_items:
        strength = item.get("memory_strength")

        if strength == "strong":
            strong_memory.append(item)
        elif strength == "weak":
            weak_memory.append(item)
        else:
            raise ValueError(
                f"Invalid memory_strength: {strength} "
                f"in memory_id={item.get('memory_id')}"
            )

    return strong_memory, weak_memory


def format_memory_item_for_prompt(item, max_evidence_chars=220):
    """
    Keep prompt-ready memory compact.

    We include:
    - memory_id
    - item_type
    - memory_strength
    - outline_usage
    - memory_text
    - selected evidence, limited to the first evidence text
    """
    selected_evidence_texts = item.get("selected_evidence_texts", [])
    first_evidence = selected_evidence_texts[0] if selected_evidence_texts else ""

    formatted = {
        "memory_id": item.get("memory_id"),
        "item_type": item.get("item_type"),
        "memory_strength": item.get("memory_strength"),
        "outline_usage": item.get("outline_usage"),
        "memory_text": truncate_text(item.get("memory_text", ""), 260),
        "evidence": truncate_text(first_evidence, max_evidence_chars),
    }

    return formatted


def format_memory_list_for_prompt(memory_items, title):
    lines = []
    lines.append(f"## {title}")
    lines.append("")
    lines.append(f"Total memory items in this section: {len(memory_items)}")
    lines.append("")

    item_type_counts = Counter(item.get("item_type", "__MISSING__") for item in memory_items)
    lines.append(f"Item type counts: {dict(item_type_counts)}")
    lines.append("")

    for item in memory_items:
        compact_item = format_memory_item_for_prompt(item)
        lines.append(json.dumps(compact_item, ensure_ascii=False))

    return "\n".join(lines)


# =========================
# Story Bible formatting
# =========================

def format_evidence_list(evidence_list, max_items=8):
    """
    Story Bible evidence can be long.
    We keep only a limited number of evidence examples per entity.
    """
    if not isinstance(evidence_list, list):
        return []

    formatted = []

    for ev in evidence_list[:max_items]:
        if not isinstance(ev, dict):
            continue

        formatted.append({
            "chunk_id": ev.get("chunk_id"),
            "chapter": ev.get("chapter"),
            "title": ev.get("title"),
            "text": truncate_text(ev.get("text", ""), 180),
        })

    return formatted


def format_story_bible_for_prompt(story_bible):
    """
    Convert Story Bible into compact but structured text.

    Phase2 uses:
    - characters
    - organizations
    - terms
    - relations
    - events
    - world_constraints

    Phase2 intentionally excludes:
    - unresolved_mentions
    """
    lines = []

    lines.append("# Story Bible")
    lines.append("")
    lines.append(
        "The following Story Bible summarizes the first-half narrative facts. "
        "Use it as the common background for all experiments."
    )
    lines.append("")
    lines.append(
        "Important: In Phase2, unresolved_mentions are intentionally excluded. "
        "Do not generate, resolve, or evaluate formal foreshadowing in this experiment."
    )
    lines.append("")

    # Characters
    lines.append("## Characters")
    characters = story_bible.get("characters", [])
    lines.append(f"Total characters: {len(characters)}")
    for ch in characters:
        if not isinstance(ch, dict):
            continue

        obj = {
            "name": ch.get("name"),
            "description": truncate_text(ch.get("description", ""), 300),
            "evidence": format_evidence_list(ch.get("evidence", []), max_items=6),
        }
        lines.append(json.dumps(obj, ensure_ascii=False))
    lines.append("")

    # Organizations
    lines.append("## Organizations")
    organizations = story_bible.get("organizations", [])
    lines.append(f"Total organizations: {len(organizations)}")
    for org in organizations:
        if not isinstance(org, dict):
            continue

        obj = {
            "name": org.get("name"),
            "description": truncate_text(org.get("description", ""), 260),
            "evidence": format_evidence_list(org.get("evidence", []), max_items=4),
        }
        lines.append(json.dumps(obj, ensure_ascii=False))
    lines.append("")

    # Terms
    lines.append("## Terms")
    terms = story_bible.get("terms", [])
    lines.append(f"Total terms: {len(terms)}")
    for term in terms:
        if not isinstance(term, dict):
            continue

        obj = {
            "name": term.get("name"),
            "description": truncate_text(term.get("description", ""), 220),
            "evidence": format_evidence_list(term.get("evidence", []), max_items=2),
        }
        lines.append(json.dumps(obj, ensure_ascii=False))
    lines.append("")

    # Relations
    lines.append("## Relations")
    relations = story_bible.get("relations", [])
    lines.append(f"Total relations: {len(relations)}")
    for rel in relations:
        if not isinstance(rel, dict):
            continue

        obj = {
            "subject": rel.get("subject"),
            "relation": rel.get("relation"),
            "object": rel.get("object"),
            "description": truncate_text(rel.get("description", ""), 260),
            "evidence": format_evidence_list(rel.get("evidence", []), max_items=3),
        }
        lines.append(json.dumps(obj, ensure_ascii=False))
    lines.append("")

    # Events
    lines.append("## Events")
    events = story_bible.get("events", [])
    lines.append(f"Total events: {len(events)}")
    for ev in events:
        if not isinstance(ev, dict):
            continue

        obj = {
            "event_id": ev.get("event_id"),
            "chapter": ev.get("chapter"),
            "title": ev.get("title"),
            "summary": truncate_text(ev.get("summary", ""), 300),
            "evidence": format_evidence_list(ev.get("evidence", []), max_items=2),
        }
        lines.append(json.dumps(obj, ensure_ascii=False))
    lines.append("")

    # Unresolved mentions are intentionally excluded.
    lines.append("## Unresolved Mentions")
    unresolved_mentions = story_bible.get("unresolved_mentions", [])
    lines.append(f"Total unresolved mentions in Story Bible: {len(unresolved_mentions)}")
    lines.append(
        "Unresolved mentions are intentionally not provided in Phase2 prompts. "
        "They will be handled separately after evidence attachment."
    )
    lines.append("")

    # World constraints
    lines.append("## World Constraints")
    world_constraints = story_bible.get("world_constraints", [])
    lines.append(f"Total world constraints: {len(world_constraints)}")
    for wc in world_constraints:
        if not isinstance(wc, dict):
            continue

        obj = {
            "constraint": truncate_text(wc.get("constraint", ""), 300),
            "evidence": format_evidence_list(wc.get("evidence", []), max_items=3),
        }
        lines.append(json.dumps(obj, ensure_ascii=False))

    return "\n".join(lines)


# =========================
# Output schema
# =========================

def get_outline_json_schema_text():
    """
    Shared schema for Experiment A/B/C.

    Phase2 no-title outline design:
    - Keeps the original A/B/C experiment conditions.
    - Does not use unresolved_mentions.
    - Does not evaluate foreshadowing resolution.
    - Does not include foreshadowing_to_resolve.
    - Does not include resolved_foreshadowing.
    - Does not generate formal chapter titles.
    - Uses continuation_detail_candidates only as optional small details
      for later prose generation.

    Experiment C additional rule:
    - main_events may use strong memory only.
    - weak memory may appear only in continuation_detail_candidates.
    """
    schema = {
        "overall_direction": "後半ストーリー全体の方向性。正式な章タイトルは生成しない。",
        "outline_summary": "後半ストーリーの簡単な要約。小説本文ではなく大綱として書く。",
        "chapters": [
            {
                "chapter_id": "ch_01",
                "chapter_goal": "この outline unit の目的。正式な章タイトルではない。",
                "main_events": [
                    {
                        "event_id": "ch_01_ev_01",
                        "event_summary": "主要イベントの内容。小説本文ではなく大綱として書く。",
                        "event_role": "このイベントが outline unit の中で果たす役割",
                        "characters": ["人物A", "人物B"],
                        "related_memory_ids": {
                            "strong": ["使用した strong memory_id。Experiment A では空配列。"],
                            "weak": []
                        }
                    }
                ],
                "conflict_or_turning_point": "この outline unit の衝突または転換点",
                "continuation_detail_candidates": [
                    {
                        "detail": "後続の本文生成で選択的に使える小さな補助的ディテール",
                        "planned_use": "このディテールを本文生成時にどのように使えるか",
                        "detail_type": "emotion / setting / action / relationship / transition / other",
                        "related_memory_ids": {
                            "strong": ["使用した strong memory_id。Experiment A では空配列。"],
                            "weak": ["Experiment C で補助的ディテールに使用した weak memory_id。A/B では空配列。"]
                        }
                    }
                ],
                "chapter_consistency_notes": [
                    "内容整合性を保つために注意すべき点"
                ]
            }
        ],
        "global_consistency_notes": [
            "物語全体の内容整合性を保つために注意すべき点"
        ],
        "global_continuation_detail_notes": [
            "後続の本文生成で選択的に利用できる補助的ディテールに関する全体メモ"
        ],
        "unused_important_memory_ids": [
            "使用しなかったが重要と判断した memory_id。該当なしの場合は空配列。"
        ]
    }

    return json.dumps(schema, ensure_ascii=False, indent=2)


# =========================
# Prompt building
# =========================

def build_common_instruction():
    return """
あなたは長編物語続編生成のための研究支援システムです。
あなたのタスクは、小説本文ではなく、後半ストーリーの構造化 outline、つまり「続編骨子」を生成することです。

重要な制約:
- 小説本文を書いてはいけません。
- 作者文体を模倣してはいけません。
- RLAIF / DPO / 文体評価は扱いません。
- 内容整合性を最優先してください。
- 人物関係、事件因果、世界設定と矛盾しないようにしてください。
- Phase2 では unresolved_mentions は使用しません。
- Phase2 では正式な伏線回収評価は行いません。
- foreshadowing_to_resolve や resolved_foreshadowing を出力してはいけません。
- continuation_detail_candidates は伏線ではありません。
- continuation_detail_candidates は、後続の本文生成時に選択的に利用できる小さな補助的ディテール候補です。
- continuation_detail_candidates を、Story Bible の unresolved_mentions として扱ってはいけません。
- Phase2 では正式な章タイトルを生成してはいけません。
- chapter_title、final_chapter_title、chapter_name などのタイトル項目を出力してはいけません。
- chapters は正式な章ではなく、後半ストーリー大綱を分割した outline unit として扱ってください。
- 出力は必ず JSON のみとしてください。
- Markdown、説明文、コードブロックは出力しないでください。
""".strip()


def build_experiment_instruction(exp_key):
    if exp_key == "exp_a":
        return """
この実験は Experiment A: Story Bible only です。
使用できる情報は Story Bible のみです。
KG-RAG verified memory は使用してはいけません。

出力 schema に related_memory_ids が必要な場合は、必ず以下のように空配列にしてください。

"related_memory_ids": {
  "strong": [],
  "weak": []
}

main_events の related_memory_ids も、continuation_detail_candidates の related_memory_ids も、必ず空配列にしてください。

目的:
Story Bible のみで、どの程度内容整合性のある後半 outline が生成できるかを確認します。
""".strip()

    if exp_key == "exp_b":
        return """
この実験は Experiment B: Story Bible + KG-RAG strong memory です。
Story Bible と strong memory のみを使用できます。
weak memory は使用してはいけません。

strong memory は supported item に基づく内容制約です。
人物関係、事件、世界設定について、strong memory と矛盾してはいけません。
使用した strong memory の memory_id を related_memory_ids.strong に記録してください。
related_memory_ids.weak は必ず空配列にしてください。

main_events でも continuation_detail_candidates でも、weak memory は使用してはいけません。
すべての related_memory_ids.weak は必ず空配列にしてください。

目的:
strong memory が outline の内容整合性、前後接続性、追跡可能性を改善するかを確認します。
""".strip()

    if exp_key == "exp_c":
        return """
この実験は Experiment C: Story Bible + KG-RAG strong memory + KG-RAG weak memory です。
Story Bible、strong memory、weak memory を使用できます。

ただし、weak memory の使用範囲には強い制限があります。

重要:
- strong memory は内容整合性を支える主要な制約として使用できます。
- weak memory は partially_supported item に基づく補助情報です。
- weak memory は、後続本文生成で使える小さな補助的ディテールとしてのみ使用できます。
- weak memory を main_events の生成根拠にしてはいけません。
- weak memory だけを根拠に重要な剧情決定をしてはいけません。
- strong memory と weak memory が衝突する場合、必ず strong memory を優先してください。

main_events に関する規則:
- main_events では strong memory のみ使用できます。
- main_events の related_memory_ids.weak は必ず空配列にしてください。
- main_events の event_summary は weak memory によって新しい主線展開を追加してはいけません。

continuation_detail_candidates に関する規則:
- weak memory は continuation_detail_candidates の補助的ディテールとしてのみ使用できます。
- weak memory を使う場合、その memory_id を continuation_detail_candidates[].related_memory_ids.weak に記録してください。
- continuation_detail_candidates は任意の小さな補助的ディテールであり、主線イベントや必須展開として扱ってはいけません。

目的:
weak memory が主線構造を変えずに、局所的な細部補足として役立つか、あるいはノイズを増やすかを確認します。
""".strip()

    raise ValueError(f"Unknown experiment key: {exp_key}")


def build_schema_definition_note():
    return """
# Schema Definition Notes

The output schema has been corrected for Phase2 no-title outline generation.

Important:
- Do not output foreshadowing_to_resolve.
- Do not output resolved_foreshadowing.
- Do not generate or resolve formal foreshadowing.
- Do not use Story Bible unresolved_mentions in Phase2.
- continuation_detail_candidates are not foreshadowing.
- continuation_detail_candidates are optional small narrative details that may be useful later during Phase3 prose generation.
- These details may include emotional hints, setting details, action hints, relationship details, transition hints, or other small supporting materials.
- continuation_detail_candidates must not be used as evidence that foreshadowing resolution has succeeded.
- Do not output chapter_title, final_chapter_title, or chapter_name.
- The chapters array is an ordered outline-unit list for later Phase3 sequential generation, not a list of finalized titled chapters.
- If no useful continuation detail is needed for an outline unit, output an empty array.

Experiment C weak memory rule:
- In Experiment C, weak memory may be used only in continuation_detail_candidates.
- In Experiment C, main_events[].related_memory_ids.weak must always be an empty array.
- Weak memory must not determine core plot structure, event order, or major causal development.
- Weak memory may only add optional local detail for later prose generation.
- Do not copy the placeholder "...". Output only actual memory_id strings that appear in the provided memory input.
""".strip()


def build_outline_prompt(exp_key, story_bible_text, strong_memory_text=None, weak_memory_text=None):
    lines = []

    lines.append(build_common_instruction())
    lines.append("")
    lines.append("# Experiment Setting")
    lines.append(build_experiment_instruction(exp_key))
    lines.append("")
    lines.append("# Phase2 Input Note")

    if exp_key == "exp_a":
        lines.append(
            "This experiment uses only the Story Bible as input. "
            "KG-RAG verified memory is not provided to this baseline prompt. "
            "Unresolved mentions are not used in Phase2."
        )
    else:
        lines.append(PHASE2_INPUT_NOTE)
        lines.append("")
        lines.append(
            "Additional correction for Phase2: unresolved-derived memory is not used. "
            "Only automatically generated strong/weak memory items are used."
        )

    lines.append("")
    lines.append(build_schema_definition_note())
    lines.append("")
    lines.append("# Required Output JSON Schema")
    lines.append("以下の schema に従って、必ず JSON のみを出力してください。")
    lines.append(get_outline_json_schema_text())
    lines.append("")
    lines.append("# Input: Story Bible")
    lines.append(story_bible_text)
    lines.append("")

    if strong_memory_text:
        lines.append("# Input: KG-RAG Strong Memory")
        lines.append(strong_memory_text)
        lines.append("")

    if weak_memory_text:
        lines.append("# Input: KG-RAG Weak Memory")
        lines.append(weak_memory_text)
        lines.append("")

    lines.append("# Final Task")
    lines.append(
        "上記の入力に基づいて、後半ストーリーの構造化 outline、つまり後続本文生成のための大綱を生成してください。"
        "出力は JSON のみです。小説本文は生成しないでください。"
        "正式な章タイトルは生成しないでください。chapter_title、final_chapter_title、chapter_name は出力禁止です。"
        "foreshadowing_to_resolve と resolved_foreshadowing は出力しないでください。"
        "continuation_detail_candidates は伏線ではなく、後続本文生成用の補助的ディテール候補として出力してください。"
    )

    if exp_key == "exp_c":
        lines.append("")
        lines.append("# Final Reminder for Experiment C")
        lines.append(
            "Experiment C では weak memory を使用できますが、weak memory は continuation_detail_candidates の補助的ディテールにのみ使用してください。"
            "main_events の related_memory_ids.weak は必ず空配列にしてください。"
            "weak memory を根拠に main_events の主線展開、事件順序、重要な因果関係を決定してはいけません。"
        )

    return "\n".join(lines)


# =========================
# Main
# =========================

def main():
    ensure_output_dirs()

    story_bible = load_json(STORY_BIBLE_PATH)
    required_data = load_json(REQUIRED_MEMORY_PATH)

    memory_items_raw = get_memory_list(required_data)
    memory_items, removed_unresolved_memory_ids = filter_out_unresolved_memory(memory_items_raw)

    strong_memory, weak_memory = split_memory_by_strength(memory_items)

    story_bible_text = format_story_bible_for_prompt(story_bible)
    strong_memory_text = format_memory_list_for_prompt(
        strong_memory,
        "KG-RAG Strong Memory"
    )
    weak_memory_text = format_memory_list_for_prompt(
        weak_memory,
        "KG-RAG Weak Memory"
    )

    prompt_map = {
        "exp_a": build_outline_prompt(
            exp_key="exp_a",
            story_bible_text=story_bible_text,
            strong_memory_text=None,
            weak_memory_text=None,
        ),
        "exp_b": build_outline_prompt(
            exp_key="exp_b",
            story_bible_text=story_bible_text,
            strong_memory_text=strong_memory_text,
            weak_memory_text=None,
        ),
        "exp_c": build_outline_prompt(
            exp_key="exp_c",
            story_bible_text=story_bible_text,
            strong_memory_text=strong_memory_text,
            weak_memory_text=weak_memory_text,
        ),
    }

    for exp_key, prompt in prompt_map.items():
        filename = EXPERIMENTS[exp_key]["prompt_filename"]
        output_path = PROMPT_DIR / filename

        with output_path.open("w", encoding="utf-8") as f:
            f.write(prompt)

        print(f"Saved prompt for {exp_key}: {output_path}")
        print(f"Prompt length: {len(prompt)} characters")
        print("-" * 60)

    print("Prompt generation finished.")
    print(f"Raw memory count: {len(memory_items_raw)}")
    print(f"Filtered Phase2 memory count: {len(memory_items)}")
    print(f"Strong memory count: {len(strong_memory)}")
    print(f"Weak memory count: {len(weak_memory)}")

    if removed_unresolved_memory_ids:
        print("Removed unresolved memory ids:")
        for memory_id in removed_unresolved_memory_ids:
            print(f"- {memory_id}")
    else:
        print("Removed unresolved memory ids: none")


if __name__ == "__main__":
    main()