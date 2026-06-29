import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


# =========================
# Basic utilities
# =========================

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def make_abs_path(project_root: Path, maybe_relative: str) -> Path:
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    return project_root / p


def compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-一-龥ぁ-んァ-ンー]", "_", name)


def truncate_text(text: Any, max_chars: int = 180) -> str:
    if text is None:
        return ""
    text = str(text).replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def first_n_texts(items: Any, max_items: int = 2, max_chars: int = 160) -> List[str]:
    if not isinstance(items, list):
        return []

    results = []
    for x in items[:max_items]:
        if isinstance(x, str):
            results.append(truncate_text(x, max_chars))
        elif isinstance(x, dict):
            text = (
                x.get("text")
                or x.get("source_paragraph")
                or x.get("summary")
                or x.get("description")
                or ""
            )
            if text:
                results.append(truncate_text(text, max_chars))
    return results


# =========================
# Story state
# =========================

def make_initial_story_state() -> Dict[str, Any]:
    return {
        "state_type": "initial_story_state",
        "completed_chapters": [],
        "current_story_summary": "",
        "current_character_states": {
            "ロゼッタ": "",
            "ホーゲル": "",
            "皇帝": "",
            "白衣の人物": "",
            "スパルタカス": ""
        },
        "important_generated_facts": [],
        "open_threads": [],
        "unresolved_usage_log": [],
        "notes": [
            "No Phase3 chapter has been generated yet.",
            "Use the Phase2 no-title outline unit as the first prose-generation target.",
            "After each generated chapter, story_state should be updated before building the next prompt."
        ]
    }


def load_story_state(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return make_initial_story_state()

    if not path.exists():
        raise FileNotFoundError(f"story_state file not found: {path}")

    return load_json(path)


# =========================
# Package loading
# =========================

def load_phase3_packages(config: Dict[str, Any]) -> Dict[str, Any]:
    project_root = Path(config["project_root"])
    package_path = make_abs_path(
        project_root,
        config["output_files"]["chapter_packages_all"]
    )

    if not package_path.exists():
        raise FileNotFoundError(
            f"Phase3 chapter package file not found: {package_path}\n"
            f"Run phase3_build_inputs.py first."
        )

    return load_json(package_path)


def find_chapter_package(packages: Dict[str, Any], chapter_id: str) -> Dict[str, Any]:
    chapters = packages.get("chapters", [])

    for ch in chapters:
        if ch.get("chapter_id") == chapter_id:
            return ch

    available = [ch.get("chapter_id") for ch in chapters if isinstance(ch, dict)]
    raise ValueError(
        f"chapter_id not found: {chapter_id}\n"
        f"Available chapters: {available}"
    )


# =========================
# Compression helpers
# =========================

def compact_source_outline(chapter_package: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compress source_outline for prompt use.

    Keep:
    - summary / goal
    - main_events without raw_event
    - continuation_detail_candidates
    - consistency notes

    Remove:
    - raw_chapter
    - raw_event
    """
    source = chapter_package.get("source_outline", {})

    compact_events = []
    for ev in source.get("events", []):
        if not isinstance(ev, dict):
            continue

        compact_events.append({
            "event_id": ev.get("event_id"),
            "event_order": ev.get("event_order"),
            "event_summary": ev.get("event_summary"),
            "event_role": ev.get("event_role"),
            "characters": ev.get("characters", []),
            "related_memory_ids": ev.get("related_memory_ids", {}),
            "required": ev.get("required", True),
            "role_in_phase3": ev.get("role_in_phase3", "main_event")
        })

    compact_details = []
    for detail in source.get("continuation_detail_candidates", []):
        if not isinstance(detail, dict):
            continue

        compact_details.append({
            "detail": detail.get("detail"),
            "planned_use": detail.get("planned_use"),
            "detail_type": detail.get("detail_type"),
            "related_memory_ids": detail.get("related_memory_ids", {})
        })

    return {
        "summary": source.get("summary", ""),
        "chapter_goal": source.get("chapter_goal", ""),
        "outline_unit_goal": source.get("outline_unit_goal", ""),
        "events": compact_events,
        "conflict_or_turning_point": source.get("conflict_or_turning_point", ""),
        "continuation_detail_candidates": compact_details,
        "chapter_consistency_notes": source.get("chapter_consistency_notes", [])
    }


def compact_memory_entry(mem: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compress memory entry for prompt use.

    Keep all memory IDs, but remove long raw fields and long source paragraphs.
    """
    return {
        "memory_id": mem.get("memory_id"),
        "item_type": mem.get("item_type"),
        "memory_strength": mem.get("memory_strength"),
        "status": mem.get("status"),
        "outline_usage": mem.get("outline_usage"),
        "content": truncate_text(mem.get("content", ""), 260),
        "selected_evidence_texts": first_n_texts(
            mem.get("selected_evidence_texts", []),
            max_items=2,
            max_chars=180
        ),
        "usage_instruction": mem.get("usage_instruction"),
        "match_method": mem.get("match_method")
    }


def compact_memory_list(memories: Any) -> List[Dict[str, Any]]:
    if not isinstance(memories, list):
        return []
    return [compact_memory_entry(m) for m in memories if isinstance(m, dict)]


def compact_story_bible_item(section_name: str, wrapper: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compress one Story Bible matched item.

    We keep all matched items, but compress each item.
    """
    match_score = wrapper.get("match_score")
    item = wrapper.get("item", {})
    key = wrapper.get("key")

    if not isinstance(item, dict):
        return {
            "match_score": match_score,
            "key": key,
            "text": truncate_text(item, 180)
        }

    evidence = item.get("evidence", [])

    if section_name == "characters":
        return {
            "match_score": match_score,
            "name": item.get("name"),
            "description": truncate_text(item.get("description", ""), 220),
            "evidence_texts": first_n_texts(evidence, max_items=2, max_chars=140)
        }

    if section_name == "organizations":
        return {
            "match_score": match_score,
            "name": item.get("name"),
            "description": truncate_text(item.get("description", ""), 220),
            "evidence_texts": first_n_texts(evidence, max_items=2, max_chars=140)
        }

    if section_name == "terms":
        return {
            "match_score": match_score,
            "name": item.get("name"),
            "description": truncate_text(item.get("description", ""), 180),
            "evidence_texts": first_n_texts(evidence, max_items=1, max_chars=120)
        }

    if section_name == "relations":
        return {
            "match_score": match_score,
            "subject": item.get("subject"),
            "relation": item.get("relation"),
            "object": item.get("object"),
            "description": truncate_text(item.get("description", ""), 220),
            "evidence_texts": first_n_texts(evidence, max_items=1, max_chars=140)
        }

    if section_name == "events":
        return {
            "match_score": match_score,
            "event_id": item.get("event_id"),
            "chapter": item.get("chapter"),
            "title": item.get("title"),
            "summary": truncate_text(item.get("summary", ""), 260),
            "evidence_texts": first_n_texts(evidence, max_items=1, max_chars=140)
        }

    if section_name == "world_constraints":
        return {
            "match_score": match_score,
            "constraint": truncate_text(item.get("constraint", ""), 260),
            "description": truncate_text(item.get("description", ""), 220),
            "evidence_texts": first_n_texts(evidence, max_items=1, max_chars=140)
        }

    if section_name == "unresolved_mentions":
        return {
            "match_score": match_score,
            "unresolved_id": item.get("unresolved_id") or item.get("id"),
            "text": item.get("unresolved_text") or item.get("text") or item.get("name"),
            "description": truncate_text(item.get("description", ""), 220),
            "evidence_texts": first_n_texts(evidence, max_items=1, max_chars=140)
        }

    # fallback
    return {
        "match_score": match_score,
        "key": key,
        "name": item.get("name"),
        "summary": truncate_text(
            item.get("summary") or item.get("description") or item.get("constraint") or "",
            220
        ),
        "evidence_texts": first_n_texts(evidence, max_items=1, max_chars=140)
    }


def compact_story_bible_constraints(chapter_package: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compress chapter-matched Story Bible constraints.

    Important:
    - This is prompt compression, not input deletion.
    - phase3_C_chapter_packages.json still keeps full material.
    """
    constraints = chapter_package.get("story_bible_constraints", {})
    result: Dict[str, Any] = {}

    if not isinstance(constraints, dict):
        return result

    for section_name, items in constraints.items():
        if not isinstance(items, list):
            continue

        result[section_name] = [
            compact_story_bible_item(section_name, wrapper)
            for wrapper in items
            if isinstance(wrapper, dict)
        ]

    return result


def compact_unresolved_entry(entry: Dict[str, Any], max_contexts: int = 3) -> Dict[str, Any]:
    contexts = entry.get("selected_context_for_generation", [])
    compact_contexts = []

    if isinstance(contexts, list):
        for ctx in contexts[:max_contexts]:
            if not isinstance(ctx, dict):
                continue
            compact_contexts.append({
                "context_id": ctx.get("context_id"),
                "text": truncate_text(ctx.get("text", ""), 180),
                "source_type": ctx.get("source_type"),
                "reason": truncate_text(ctx.get("reason", ""), 160)
            })

    return {
        "unresolved_id": entry.get("unresolved_id"),
        "unresolved_text": entry.get("unresolved_text"),
        "context_status": entry.get("context_status"),
        "usage_instruction": entry.get("usage_instruction"),
        "do_not_resolve": entry.get("do_not_resolve", True),
        "must_not_drive_chapter_plot": entry.get("must_not_drive_chapter_plot", True),
        "special_note": entry.get("special_note", ""),
        "selected_context_for_generation_compact": compact_contexts
    }


def compact_unresolved_pool(packages: Dict[str, Any]) -> List[Dict[str, Any]]:
    pool = packages.get("global_unresolved_pool", [])
    if not isinstance(pool, list):
        return []
    return [
        compact_unresolved_entry(x)
        for x in pool
        if isinstance(x, dict)
    ]


def compact_story_state(story_state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep story_state as-is for now, but protect against accidental huge fields later.
    """
    return {
        "state_type": story_state.get("state_type"),
        "completed_chapters": story_state.get("completed_chapters", []),
        "current_story_summary": truncate_text(
            story_state.get("current_story_summary", ""),
            1200
        ),
        "current_character_states": story_state.get("current_character_states", {}),
        "important_generated_facts": story_state.get("important_generated_facts", []),
        "open_threads": story_state.get("open_threads", []),
        "unresolved_usage_log": story_state.get("unresolved_usage_log", []),
        "notes": story_state.get("notes", [])
    }


# =========================
# Prompt formatting
# =========================

def format_header(packages: Dict[str, Any], chapter_package: Dict[str, Any]) -> str:
    return f"""
あなたは長編物語続編生成のための研究支援システムです。
あなたのタスクは、Phase2 で作成された no-title outline unit をもとに、Phase3 の続編本文を1単位だけ生成することです。

# Current Target
- phase: {packages.get("phase")}
- condition: {packages.get("condition")}
- run_id: {packages.get("run_id")}
- chapter_id: {chapter_package.get("chapter_id")}
- outline_unit_id: {chapter_package.get("outline_unit_id")}
- chapter_index: {chapter_package.get("chapter_index")}

# Important Phase3 Position
- Phase3 は本文生成段階です。
- ただし、最終的な作者文体最適化は Phase4 で行います。
- Phase3 では、内容整合性、人物状態、事件因果、世界設定の維持を優先してください。
- Phase2 の outline unit は正式な章タイトルではありません。
- final_chapter_title は、本文生成後に内容に合わせて短く決めてください。
""".strip()


def format_global_rules(packages: Dict[str, Any], chapter_package: Dict[str, Any]) -> str:
    global_rules = packages.get("global_generation_rules", {})
    chapter_rules = chapter_package.get("chapter_generation_rules", {})
    memory_rules = chapter_package.get("memory_usage_rules", {})
    unresolved_rule = chapter_package.get("unresolved_usage_rule", {})
    story_rule = chapter_package.get("story_bible_usage_rule", {})

    compact_rules = {
        "global_generation_rules": global_rules,
        "chapter_generation_rules": chapter_rules,
        "memory_usage_rules": memory_rules,
        "story_bible_usage_rule": story_rule,
        "unresolved_usage_rule": unresolved_rule
    }

    return f"""
# Global Generation Rules

以下の規則を必ず守ってください。

## Outline
- main_events は、この outline unit の中核です。順序を守って本文化してください。
- continuation_detail_candidates は任意の局所ディテールです。自然に合う場合のみ使用してください。
- 新しい主線事件を勝手に追加してはいけません。
- event order を変更してはいけません。

## Story Bible
- Story Bible は背景知識として参照できます。
- ただし、すべての情報を本文へ強制的に入れてはいけません。
- 現在の outline unit に自然に関係する事実だけを使ってください。
- 背景説明を過剰に長くしないでください。

## Strong Memory
- strong memory は内容整合性制約です。
- 明示的に関連付けられた strong memory は、人物状態・事件因果・世界設定の制約として必ず尊重してください。
- strong memory と矛盾する展開を書いてはいけません。
- strong memory をすべて説明文として列挙する必要はありません。矛盾回避と自然な描写のために使ってください。

## Weak Memory
- weak memory は optional local detail です。
- weak memory は main_events を動かしてはいけません。
- weak memory は事件順序、主線展開、重要因果を決定してはいけません。
- weak memory は自然に合う場合のみ、細部描写や局所補助として使ってください。
- strong memory と weak memory が衝突する場合、必ず strong memory を優先してください。

## Unresolved Context
- unresolved context は全体の任意補助情報です。
- 伏線風の反復、雰囲気、記憶断片、未解決感の保持として使うことはできます。
- ただし、outline が明示的に要求しない限り、未解決項目を解決してはいけません。
- すべての unresolved を無理に入れてはいけません。
- limited_context の項目は、軽い言及に留め、主線化してはいけません。

## Title
- Phase2 は正式な章タイトルを生成していません。
- この Phase3 出力では、本文生成後に final_chapter_title を1つだけ提案してください。
- final_chapter_title は短く、本文内容に基づくものにしてください。

# Machine-readable Core Rules
{compact_json(compact_rules)}
""".strip()


def format_story_state(story_state: Dict[str, Any]) -> str:
    return f"""
# Current Story State

ch_01 の場合は initial_story_state です。
ch_02 以降では、前章までの生成結果を反映した story_state を必ず参照してください。

{compact_json(compact_story_state(story_state))}
""".strip()


def format_source_outline(chapter_package: Dict[str, Any]) -> str:
    return f"""
# Source Outline Unit

この outline unit を本文化してください。
main_events の順序を守ってください。
continuation_detail_candidates は任意です。自然に使える場合のみ使ってください。

{compact_json(compact_source_outline(chapter_package))}
""".strip()


def format_memory(chapter_package: Dict[str, Any]) -> str:
    related_ids = chapter_package.get("related_memory_ids_from_outline", {})
    strong_memory = compact_memory_list(chapter_package.get("strong_memory", []))
    weak_memory = compact_memory_list(chapter_package.get("weak_memory", []))

    return f"""
# Related Memory

## Related Memory IDs from Phase2 Outline

{compact_json(related_ids)}

## Strong Memory

strong memory は内容整合性制約です。
すべてを本文に説明として書く必要はありませんが、矛盾してはいけません。

{compact_json(strong_memory)}

## Weak Memory

weak memory は optional local detail です。
main_events の根拠にしてはいけません。
自然に合う場合のみ、細部として使ってください。

{compact_json(weak_memory)}
""".strip()


def format_story_bible_context(chapter_package: Dict[str, Any], packages: Dict[str, Any]) -> str:
    global_story_bible = packages.get("global_story_bible", {})
    top_level_keys = list(global_story_bible.keys()) if isinstance(global_story_bible, dict) else []

    compact_constraints = compact_story_bible_constraints(chapter_package)

    section_counts = {
        section: len(items) if isinstance(items, list) else 0
        for section, items in compact_constraints.items()
    }

    return f"""
# Story Bible Context

Story Bible 全体は phase3_C_chapter_packages.json に保持されています。
この prompt では、現在の outline unit と関連する Story Bible constraints を圧縮して示します。

重要:
- これは情報削除ではなく prompt 圧縮です。
- すべてを本文に入れる必要はありません。
- 現在の outline unit に自然に関係する情報のみ使ってください。

global_story_bible_top_level_keys:
{compact_json(top_level_keys)}

chapter_matched_story_bible_section_counts:
{compact_json(section_counts)}

chapter_matched_story_bible_constraints_compact:
{compact_json(compact_constraints)}
""".strip()


def format_unresolved_context(packages: Dict[str, Any]) -> str:
    unresolved_summary = packages.get("global_unresolved_summary", {})
    compact_pool = compact_unresolved_pool(packages)

    return f"""
# Global Unresolved Context

以下は Phase3 で利用可能な unresolved context の圧縮版です。
これは全章共通の optional auxiliary context です。

重要:
- すべてを使う必要はありません。
- 現在の outline unit に自然に関係する場合のみ使ってください。
- 未解決項目を勝手に解決してはいけません。
- limited_context は軽い言及に留めてください。
- unresolved context は主線事件を駆動してはいけません。

global_unresolved_summary:
{compact_json(unresolved_summary)}

global_unresolved_pool_compact:
{compact_json(compact_pool)}
""".strip()


def format_output_schema(chapter_package: Dict[str, Any]) -> str:
    chapter_id = chapter_package.get("chapter_id")
    outline_unit_id = chapter_package.get("outline_unit_id")
    chapter_index = chapter_package.get("chapter_index")

    schema = {
        "phase": "phase3",
        "condition": "C",
        "run_id": "run_001",
        "chapter_id": chapter_id,
        "outline_unit_id": outline_unit_id,
        "chapter_index": chapter_index,
        "final_chapter_title": "本文生成後に決めた短い章タイトル",
        "generated_text": "ここに日本語の続編本文を書く。1200〜1800字程度を目安にする。",
        "used_information": {
            "used_strong_memory_ids": [],
            "used_weak_memory_ids": [],
            "used_story_bible_items_summary": [],
            "used_unresolved_ids": []
        },
        "chapter_summary": "この生成本文の短い要約",
        "important_generated_facts": [
            "この章で新たに確定した事実"
        ],
        "character_state_updates": [
            {
                "character": "ロゼッタ",
                "state_update": "この章の最後時点での状態"
            }
        ],
        "open_threads": [
            "次章以降に残る未解決の状況や問題"
        ],
        "ending_state": "この章の終わりの状況",
        "self_check": {
            "outline_order_preserved": True,
            "main_events_all_covered": True,
            "no_major_new_plot_added": True,
            "strong_memory_respected": True,
            "weak_memory_used_only_as_detail": True,
            "weak_memory_did_not_drive_main_events": True,
            "story_bible_used_reasonably": True,
            "unresolved_not_forced": True,
            "unresolved_not_resolved_without_support": True,
            "continuity_with_previous_story_state": True,
            "final_title_based_on_generated_text": True,
            "warnings": []
        }
    }

    return f"""
# Required Output JSON Schema

必ず以下の JSON schema に従って出力してください。

重要:
- 出力は JSON のみ。
- Markdown、コードブロック、説明文は禁止。
- generated_text は日本語本文。
- final_chapter_title は Phase3 本文生成後に決める短いタイトル。
- self_check には、問題があれば warnings に具体的に書いてください。

{compact_json(schema)}
""".strip()


def build_prompt(
    packages: Dict[str, Any],
    chapter_package: Dict[str, Any],
    story_state: Dict[str, Any]
) -> str:
    sections = [
        format_header(packages, chapter_package),
        format_global_rules(packages, chapter_package),
        format_story_state(story_state),
        format_source_outline(chapter_package),
        format_memory(chapter_package),
        format_story_bible_context(chapter_package, packages),
        format_unresolved_context(packages),
        format_output_schema(chapter_package),
        """
# Final Instruction

上記の情報を参考に、現在の outline unit の本文だけを生成してください。

生成方針:
- main_events を順番に本文化する。
- strong memory と矛盾しない。
- weak memory は自然に合う場合のみ細部として使う。
- Story Bible は必要な背景として使うが、説明過多にしない。
- unresolved context は自然に響かせる程度でよく、無理に解決しない。
- Phase4 前なので、作者文体の完全再現より内容整合性を優先する。
- 最後に、この本文にふさわしい final_chapter_title を JSON 内で提案する。

# Prose Quality Requirements

これは「あらすじ」ではなく「小説本文」です。
以下を必ず守ってください。

- generated_text は 1200〜1800 字程度を目標にしてください。
- 「〜に直面した」「〜を決意した」「〜を固める」だけで済ませず、行動・感覚・会話・場面描写で示してください。
- 事件を説明するだけではなく、読者がその場にいるように描写してください。
- ロゼッタの意識、身体感覚、拘束音、金属音、視界の揺れなどを使って場面を具体化してください。
- ホーゲルの決意は説明だけでなく、傷、呼吸、観察、手掛かりを拾う行動によって示してください。
- 白衣の人物は登場させても正体を断定せず、観察者・研究側の不気味な存在として留めてください。
- スパルタカスはこの章で元通りの内的対話相手として復帰させないでください。
- 章末に「物語は新たな一歩を踏み出す」「これから試練が待ち受ける」などのメタ的・総括的な文を書かないでください。
- 章末は、次章につながる具体的な状況・行動・感覚で終えてください。

# Character State Update Requirements

character_state_updates には、この章で状態が重要になった人物・存在をできるだけ含めてください。

最低限、可能であれば以下を含めてください。
- ロゼッタ
- ホーゲル
- 皇帝
- 白衣の人物
- スパルタカス

ただし、本文で明確に扱っていない人物については無理に新情報を作らず、「状態変化なし」または「正体不明のまま」など、整合的に書いてください。
""".strip()
    ]

    return "\n\n".join(sections)


# =========================
# Build prompts
# =========================

def build_prompt_for_chapter(
    config: Dict[str, Any],
    packages: Dict[str, Any],
    chapter_id: str,
    story_state: Dict[str, Any]
) -> Dict[str, Any]:
    project_root = Path(config["project_root"])
    output_dirs = config.get("output_dirs", {})
    prompt_dir = make_abs_path(
        project_root,
        output_dirs.get("prompts", "phase3/prompts/chapter_prompts")
    )

    chapter_package = find_chapter_package(packages, chapter_id)
    prompt_text = build_prompt(
        packages=packages,
        chapter_package=chapter_package,
        story_state=story_state
    )

    prompt_path = prompt_dir / f"{safe_filename(chapter_id)}_prompt.txt"
    save_text(prompt_text, prompt_path)

    return {
        "chapter_id": chapter_id,
        "outline_unit_id": chapter_package.get("outline_unit_id"),
        "chapter_index": chapter_package.get("chapter_index"),
        "prompt_path": str(prompt_path),
        "prompt_length_chars": len(prompt_text),
        "story_state_type": story_state.get("state_type", "unknown"),
        "final_chapter_title_before_generation": chapter_package.get("final_chapter_title")
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="phase3/config/phase3_config_C.json",
        help="Path to phase3 config json."
    )
    parser.add_argument(
        "--chapter-id",
        type=str,
        default="ch_01",
        help="Target chapter / outline unit id. Default: ch_01"
    )
    parser.add_argument(
        "--story-state",
        type=str,
        default=None,
        help="Path to current story_state json. If omitted, initial story state is used."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "Build static prompts for all outline units using the same story_state. "
            "Not recommended for real sequential generation."
        )
    )

    args = parser.parse_args()

    config_path = Path(args.config)

    if not config_path.exists():
        alt = Path("D:/VS code/code/kenkyuu pshpsh8") / args.config
        if alt.exists():
            config_path = alt

    if not config_path.exists():
        alt = Path("D:/VS code/code/kenkyuu") / args.config
        if alt.exists():
            config_path = alt

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {args.config}")

    config = load_json(config_path)
    project_root = Path(config["project_root"])

    packages = load_phase3_packages(config)

    story_state_path = Path(args.story_state) if args.story_state else None
    if story_state_path and not story_state_path.is_absolute():
        story_state_path = project_root / story_state_path

    story_state = load_story_state(story_state_path)

    build_results = []

    if args.all:
        print("[WARNING] --all builds static prompts with the same story_state.")
        print("[WARNING] Real Phase3 generation should be sequential:")
        print("[WARNING] ch_01 -> update story_state -> ch_02 -> update story_state ...")

        for ch in packages.get("chapters", []):
            chapter_id = ch.get("chapter_id")
            result = build_prompt_for_chapter(
                config=config,
                packages=packages,
                chapter_id=chapter_id,
                story_state=story_state
            )
            build_results.append(result)

    else:
        result = build_prompt_for_chapter(
            config=config,
            packages=packages,
            chapter_id=args.chapter_id,
            story_state=story_state
        )
        build_results.append(result)

    prompt_summary = {
        "phase": "phase3",
        "task": "prompt_building",
        "condition": packages.get("condition"),
        "run_id": packages.get("run_id"),
        "config_path": str(config_path),
        "story_state_path": str(story_state_path) if story_state_path else None,
        "story_state_type": story_state.get("state_type", "unknown"),
        "built_prompts": build_results,
        "notes": [
            "This script only builds prompts. It does not call the LLM.",
            "For real sequential generation, build ch_01 prompt first, generate ch_01, update story_state, then build ch_02 prompt.",
            "This prompt uses compressed representations of Story Bible, memory, and unresolved context.",
            "Compression is for prompt readability, not for deleting source material from the Phase3 packages.",
            "Weak memory remains detail-only and must not drive main events.",
            "Unresolved context remains optional and must not be forced or resolved without support."
        ]
    }

    output_dirs = config.get("output_dirs", {})
    prompt_dir = make_abs_path(
        project_root,
        output_dirs.get("prompts", "phase3/prompts/chapter_prompts")
    )
    summary_path = prompt_dir.parent / "phase3_prompt_build_summary.json"
    save_json(prompt_summary, summary_path)

    print("[DONE] Phase3 prompt(s) built.")
    for item in build_results:
        print(
            f"  {item['chapter_id']}: "
            f"{item['prompt_path']} "
            f"({item['prompt_length_chars']} chars)"
        )

    print(f"[OUT] Prompt build summary: {summary_path}")

    if not args.all:
        print("")
        print("[NEXT]")
        print("Open the generated prompt and inspect it before calling LLM.")
        print("Recommended first step:")
        print(f"  Check: {build_results[0]['prompt_path']}")


if __name__ == "__main__":
    main()