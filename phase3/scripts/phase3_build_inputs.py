import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional


# =========================
# Basic utilities
# =========================

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def flatten_text(obj: Any, max_len: int = 20000) -> str:
    parts: List[str] = []

    def walk(x: Any):
        if isinstance(x, dict):
            for k, v in x.items():
                parts.append(str(k))
                walk(v)
        elif isinstance(x, list):
            for item in x:
                walk(item)
        elif x is not None:
            parts.append(str(x))

    walk(obj)
    text = " ".join(parts)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len]


def tokenize_for_match(text: str) -> List[str]:
    if not text:
        return []

    tokens = re.findall(r"[一-龥ぁ-んァ-ンーA-Za-z0-9・《》]+", str(text))

    stopwords = {
        "こと", "もの", "ため", "それ", "これ", "よう",
        "する", "いる", "ある", "なる", "できる",
        "そして", "また", "しかし",
        "chapter", "event", "summary", "content", "text", "id",
        "strong", "weak", "related", "memory"
    }

    results = []
    for t in tokens:
        t = t.strip()
        if len(t) <= 1:
            continue
        if t.lower() in stopwords:
            continue
        results.append(t)

    return results


def keyword_overlap_score(a: str, b: str) -> int:
    ta = set(tokenize_for_match(a))
    tb = set(tokenize_for_match(b))
    if not ta or not tb:
        return 0
    return len(ta & tb)


def make_abs_path(project_root: Path, maybe_relative: str) -> Path:
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    return project_root / p


def resolve_json_input(path: Path, purpose: str) -> Path:
    """
    Accept:
    1. exact .json file
    2. path without suffix but actual .json exists
    3. directory containing json files
    """
    if path.exists() and path.is_file():
        return path

    if not path.suffix:
        candidate = Path(str(path) + ".json")
        if candidate.exists() and candidate.is_file():
            return candidate

    if path.exists() and path.is_dir():
        json_files = sorted(path.rglob("*.json"))

        if not json_files:
            raise FileNotFoundError(f"[{purpose}] No .json files found in directory: {path}")

        if len(json_files) == 1:
            return json_files[0]

        purpose_keywords = {
            "outline": ["outline", "exp_c", "story_bible_strong_weak"],
            "story_bible": ["story_bible", "bible"],
            "verified_memory": ["required", "outline_memory", "verified_memory"],
            "unresolved_context": ["unresolved_candidates_for_generation", "unresolved"]
        }

        keywords = purpose_keywords.get(purpose, [])
        scored = []
        for jf in json_files:
            name = jf.name.lower()
            score = sum(1 for kw in keywords if kw.lower() in name)
            scored.append((score, jf))

        scored.sort(key=lambda x: (-x[0], str(x[1])))

        if scored[0][0] > 0:
            return scored[0][1]

        msg = "\n".join(str(x) for x in json_files[:30])
        raise RuntimeError(
            f"[{purpose}] Multiple json files found, but cannot decide automatically.\n"
            f"Please specify the exact file path in config.\nCandidates:\n{msg}"
        )

    raise FileNotFoundError(f"[{purpose}] Cannot resolve json input: {path}")


def unique_keep_order(items: List[Any]) -> List[str]:
    seen = set()
    result = []
    for x in items:
        x = str(x).strip()
        if x and x not in seen:
            seen.add(x)
            result.append(x)
    return result


def parse_limit(value: Any, default: Optional[int] = None) -> Optional[int]:
    """
    Parse package setting limit.

    Returns:
    - None means unlimited.
    - int means limited.
    """
    if value is None:
        return default

    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"unlimited", "none", "null", "no_limit", "all"}:
            return None
        if v == "":
            return default

    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def apply_limit(items: List[Any], limit: Optional[int]) -> List[Any]:
    """
    Apply optional limit.
    None means unlimited.
    """
    if limit is None:
        return items
    return items[:limit]


# =========================
# Outline extraction
# =========================

def find_first_list_by_keys(obj: Any, keys: List[str]) -> List[Any]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in keys and isinstance(v, list):
                return v
        for v in obj.values():
            found = find_first_list_by_keys(v, keys)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = find_first_list_by_keys(item, keys)
            if found:
                return found
    return []


def extract_chapters(outline_data: Any) -> List[Dict[str, Any]]:
    candidate_keys = [
        "chapters",
        "chapter_outlines",
        "outline_chapters",
        "generated_outline",
        "outline"
    ]

    if isinstance(outline_data, dict):
        chapters = find_first_list_by_keys(outline_data, candidate_keys)
        if chapters:
            return normalize_chapters(chapters)

    if isinstance(outline_data, list):
        if all(isinstance(x, dict) for x in outline_data):
            return normalize_chapters(outline_data)

    raise RuntimeError(
        "Could not extract chapters / outline units from outline file. "
        "Please check the outline JSON structure."
    )


def normalize_chapters(chapters: List[Any]) -> List[Dict[str, Any]]:
    """
    Normalize Phase2 no-title outline units for Phase3.

    Important:
    - Phase2 now generates ordered outline units, not finalized titled chapters.
    - chapter_title is intentionally not used.
    - final_chapter_title must be generated later after Phase3 prose generation.
    """
    normalized: List[Dict[str, Any]] = []

    for idx, ch in enumerate(chapters, start=1):
        if not isinstance(ch, dict):
            ch = {"raw_chapter": ch}

        chapter_id = (
            ch.get("chapter_id")
            or ch.get("outline_unit_id")
            or ch.get("id")
            or ch.get("chapterId")
            or f"ch_{idx:02d}"
        )

        chapter_goal = (
            ch.get("chapter_goal")
            or ch.get("goal")
            or ch.get("outline_unit_goal")
            or ""
        )

        summary = (
            ch.get("summary")
            or ch.get("chapter_summary")
            or ch.get("outline_summary")
            or chapter_goal
            or ch.get("description")
            or ""
        )

        events = (
            ch.get("events")
            or ch.get("main_events")
            or ch.get("event_list")
            or ch.get("plot_events")
            or []
        )

        if not isinstance(events, list):
            events = [events]

        normalized_events = []

        for e_idx, ev in enumerate(events, start=1):
            if isinstance(ev, dict):
                ev_summary = (
                    ev.get("event_summary")
                    or ev.get("summary")
                    or ev.get("description")
                    or ev.get("content")
                    or flatten_text(ev, max_len=2000)
                )

                event_id = (
                    ev.get("event_id")
                    or ev.get("id")
                    or f"{chapter_id}_ev_{e_idx:02d}"
                )

                normalized_events.append({
                    "event_id": str(event_id),
                    "event_order": e_idx,
                    "event_summary": ev_summary,
                    "event_role": ev.get("event_role", ""),
                    "characters": ev.get("characters", []),
                    "related_memory_ids": ev.get(
                        "related_memory_ids",
                        {"strong": [], "weak": []}
                    ),
                    "raw_event": ev,
                    "required": True,
                    "role_in_phase3": "main_event"
                })
            else:
                normalized_events.append({
                    "event_id": f"{chapter_id}_ev_{e_idx:02d}",
                    "event_order": e_idx,
                    "event_summary": str(ev),
                    "event_role": "",
                    "characters": [],
                    "related_memory_ids": {"strong": [], "weak": []},
                    "raw_event": ev,
                    "required": True,
                    "role_in_phase3": "main_event"
                })

        continuation_detail_candidates = ch.get("continuation_detail_candidates", [])
        if not isinstance(continuation_detail_candidates, list):
            continuation_detail_candidates = []

        chapter_consistency_notes = ch.get("chapter_consistency_notes", [])
        if not isinstance(chapter_consistency_notes, list):
            chapter_consistency_notes = []

        normalized.append({
            "chapter_id": str(chapter_id),
            "chapter_index": idx,

            "outline_unit_id": str(chapter_id),
            "final_chapter_title": None,
            "phase2_outline_unit_note": (
                "This is an ordered Phase2 outline unit, not a finalized chapter title."
            ),

            "source_outline": {
                "summary": summary,
                "chapter_goal": chapter_goal,
                "outline_unit_goal": chapter_goal,
                "events": normalized_events,
                "conflict_or_turning_point": ch.get("conflict_or_turning_point", ""),
                "continuation_detail_candidates": continuation_detail_candidates,
                "chapter_consistency_notes": chapter_consistency_notes,
                "raw_chapter": ch
            }
        })

    return normalized


def normalize_related_id_dict(related: Any) -> Dict[str, List[str]]:
    """
    Normalize related_memory_ids and remove placeholder values.
    """
    result = {
        "strong": [],
        "weak": []
    }

    if not isinstance(related, dict):
        return result

    placeholder_values = {
        "...",
        "使用した strong memory_id。Experiment A では空配列。",
        "Experiment C で補助的ディテールに使用した weak memory_id。A/B では空配列。",
        "使用しなかったが重要と判断した memory_id。該当なしの場合は空配列。"
    }

    for slot in ["strong", "weak"]:
        value = related.get(slot, [])

        if isinstance(value, list):
            ids = value
        elif value:
            ids = [value]
        else:
            ids = []

        cleaned = []
        for x in ids:
            x = str(x).strip()
            if not x:
                continue
            if x in placeholder_values:
                continue
            if "memory_id" in x and "kg_rag" not in x:
                continue
            cleaned.append(x)

        result[slot] = unique_keep_order(cleaned)

    return result


def extract_related_memory_ids_from_chapter(chapter: Dict[str, Any]) -> Dict[str, List[str]]:
    """
    Extract related_memory_ids from Phase2 no-title outline.

    Scheme B:
    - main_events may use strong memory.
    - main_events must not use weak memory.
    - continuation_detail_candidates may use strong and weak memory.
    - weak memory selected for Phase3 must come only from continuation_detail_candidates.
    """
    source_outline = chapter.get("source_outline", {})

    main_event_strong: List[str] = []
    main_event_weak: List[str] = []

    detail_strong: List[str] = []
    detail_weak: List[str] = []

    events = source_outline.get("events", [])
    if isinstance(events, list):
        for ev in events:
            if not isinstance(ev, dict):
                continue

            related = normalize_related_id_dict(ev.get("related_memory_ids", {}))
            main_event_strong.extend(related["strong"])
            main_event_weak.extend(related["weak"])

    details = source_outline.get("continuation_detail_candidates", [])
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, dict):
                continue

            related = normalize_related_id_dict(detail.get("related_memory_ids", {}))
            detail_strong.extend(related["strong"])
            detail_weak.extend(related["weak"])

    main_event_strong = unique_keep_order(main_event_strong)
    main_event_weak = unique_keep_order(main_event_weak)
    detail_strong = unique_keep_order(detail_strong)
    detail_weak = unique_keep_order(detail_weak)

    return {
        "main_event_strong": main_event_strong,
        "main_event_weak": main_event_weak,

        "detail_strong": detail_strong,
        "detail_weak": detail_weak,

        # Strong memory can be used for main outline consistency and local detail.
        "strong": unique_keep_order(main_event_strong + detail_strong),

        # Scheme B:
        # weak memory is allowed only from continuation_detail_candidates.
        "weak": detail_weak,

        # For validation / reporting only.
        "all_weak": unique_keep_order(main_event_weak + detail_weak),
    }


# =========================
# Memory extraction
# =========================

def find_memory_item_list(memory_data: Any) -> List[Dict[str, Any]]:
    """
    Expected structure:
    {
      "count": 205,
      "memory": [...]
    }
    """
    if isinstance(memory_data, list):
        return [x for x in memory_data if isinstance(x, dict)]

    if isinstance(memory_data, dict):
        for key in ["memory", "memories", "items", "data"]:
            value = memory_data.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]

    return []


def extract_memory_entries(memory_data: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split Phase1 outline memory into strong / weak.

    strong = memory_strength == "strong"
    weak   = memory_strength == "weak"
    """
    raw_items = find_memory_item_list(memory_data)

    strong: List[Dict[str, Any]] = []
    weak: List[Dict[str, Any]] = []
    seen = set()

    for i, d in enumerate(raw_items, start=1):
        memory_id = d.get("memory_id") or d.get("id") or f"memory_{i:04d}"
        memory_id = str(memory_id)

        if memory_id in seen:
            continue
        seen.add(memory_id)

        memory_strength = str(d.get("memory_strength", "")).lower().strip()

        memory_text = (
            d.get("memory_text")
            or d.get("content")
            or d.get("text")
            or d.get("summary")
            or ""
        )

        item_type = d.get("item_type") or d.get("type") or d.get("category") or ""

        selected_evidence_texts = d.get("selected_evidence_texts", [])
        evidence_chunks = d.get("evidence_chunks", [])

        entry = {
            "memory_id": memory_id,
            "item_type": item_type,
            "content": memory_text,
            "memory_strength": memory_strength,
            "outline_usage": d.get("outline_usage", ""),
            "selected_evidence_texts": selected_evidence_texts,
            "evidence": evidence_chunks,
            "raw_memory": d
        }

        if memory_strength == "strong":
            entry["status"] = "supported"
            entry["usage_instruction"] = "must_follow"
            strong.append(entry)

        elif memory_strength == "weak":
            entry["status"] = "partially_supported"
            entry["usage_instruction"] = "optional_local_detail_only"
            weak.append(entry)

    return strong, weak


def select_memory_for_chapter(
    chapter: Dict[str, Any],
    memory_entries: List[Dict[str, Any]],
    max_items: Optional[int],
    preferred_ids: Optional[List[str]] = None
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Select memory for a chapter / outline unit.

    Phase3 policy:
    - Use only exact memory_id links from Phase2 outline related_memory_ids.
    - Do not use keyword-overlap fallback.
    - If max_items is None, do not hard-limit memory count.
    """
    preferred_ids = preferred_ids or []

    memory_index = {
        str(mem.get("memory_id", "")): mem
        for mem in memory_entries
    }

    selected: List[Dict[str, Any]] = []
    selected_ids = set()
    missing_ids: List[str] = []

    for mid in preferred_ids:
        mid = str(mid).strip()

        if not mid:
            continue

        if mid in selected_ids:
            continue

        mem = memory_index.get(mid)

        if not mem:
            missing_ids.append(mid)
            continue

        selected.append({
            "memory_id": mem.get("memory_id", ""),
            "item_type": mem.get("item_type", ""),
            "content": mem.get("content", ""),
            "status": mem.get("status", ""),
            "memory_strength": mem.get("memory_strength", ""),
            "outline_usage": mem.get("outline_usage", ""),
            "selected_evidence_texts": mem.get("selected_evidence_texts", []),
            "evidence": mem.get("evidence", []),
            "usage_instruction": mem.get("usage_instruction", ""),
            "match_method": "exact_related_memory_id",
            "match_score": 999
        })

        selected_ids.add(mid)

        if max_items is not None and len(selected) >= max_items:
            break

    return selected, missing_ids


# =========================
# Story Bible constraints
# =========================

def simplify_story_bible_for_chapter(
    story_bible: Any,
    chapter: Dict[str, Any],
    max_items_per_section: Optional[int]
) -> Dict[str, Any]:
    """
    Lightweight extraction from Story Bible.

    Phase3 policy:
    - If config says "unlimited", do not hard-limit matched Story Bible items.
    - This function still performs relevance matching so that each outline unit
      has a chapter-specific Story Bible subset.
    - The full Story Bible is also stored globally in packages["global_story_bible"].
    """
    chapter_text = flatten_text(chapter)

    if not isinstance(story_bible, dict):
        return {
            "raw_story_bible_note": "Story Bible is not a dict. Full structure not simplified.",
            "matched_items": []
        }

    result: Dict[str, Any] = {}

    for section_name, section_value in story_bible.items():
        if str(section_name).startswith("_"):
            continue

        section_items = []

        if isinstance(section_value, list):
            for item in section_value:
                item_text = flatten_text(item, max_len=3000)
                score = keyword_overlap_score(chapter_text, item_text)
                if score > 0:
                    section_items.append({
                        "match_score": score,
                        "item": item
                    })

        elif isinstance(section_value, dict):
            for k, v in section_value.items():
                item_text = str(k) + " " + flatten_text(v, max_len=3000)
                score = keyword_overlap_score(chapter_text, item_text)
                if score > 0:
                    section_items.append({
                        "match_score": score,
                        "key": k,
                        "item": v
                    })

        else:
            continue

        section_items.sort(key=lambda x: -x["match_score"])

        if section_items:
            result[section_name] = apply_limit(section_items, max_items_per_section)

    return result


# =========================
# Unresolved extraction
# =========================

def find_unresolved_item_list(unresolved_data: Any) -> List[Dict[str, Any]]:
    """
    IMPORTANT:
    Do NOT recursively collect nested dicts.

    The correct unresolved file usually has:
    {
      "summary": {"num_items": 7, ...},
      "items": [...]
    }
    """
    if isinstance(unresolved_data, list):
        return [x for x in unresolved_data if isinstance(x, dict)]

    if isinstance(unresolved_data, dict):
        value = unresolved_data.get("items")
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]

        for key in [
            "unresolved",
            "unresolved_items",
            "unresolved_mentions",
            "candidates",
            "phase3_items",
            "phase3_unresolved_items"
        ]:
            value = unresolved_data.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]

    return []


def normalize_unresolved_entries(unresolved_data: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_items = find_unresolved_item_list(unresolved_data)

    entries: List[Dict[str, Any]] = []
    seen = set()

    for i, d in enumerate(raw_items, start=1):
        should_enter = d.get("should_enter_phase3", True)
        if should_enter is False:
            continue

        unresolved_id = (
            d.get("unresolved_id")
            or d.get("id")
            or d.get("item_id")
            or f"unresolved_{i:03d}"
        )

        unresolved_text = (
            d.get("unresolved_text")
            or d.get("mention")
            or d.get("name")
            or d.get("title")
            or ""
        )

        context_status = (
            d.get("context_status")
            or d.get("context_level")
            or d.get("context_richness")
            or ""
        )

        selected_context = (
            d.get("selected_context_for_generation")
            or d.get("selected_context_units")
            or d.get("context_units")
            or d.get("selected_context")
            or []
        )

        story_bible_evidence = d.get("story_bible_evidence", [])
        generation_guidance = d.get("generation_guidance", {})
        trace = d.get("trace", {})

        key = (str(unresolved_id), str(unresolved_text))
        if key in seen:
            continue
        seen.add(key)

        usage_instruction = "optional_auxiliary_context"
        special_note = ""

        if "limited" in str(context_status).lower():
            usage_instruction = "light_mention_only"
            special_note = "limited_context: do not expand into main plot"

        if "ミスター・ワン" in str(unresolved_text) or "Mr. One" in str(unresolved_text):
            usage_instruction = "light_mention_only"
            special_note = "ミスター・ワン has limited source context. Use only as a light reference."

        entry = {
            "unresolved_id": str(unresolved_id),
            "unresolved_text": unresolved_text,
            "should_enter_phase3": True,
            "context_status": context_status,
            "story_bible_evidence": story_bible_evidence,
            "selected_context_for_generation": selected_context,
            "generation_guidance": generation_guidance,
            "trace": trace,
            "usage_instruction": usage_instruction,
            "do_not_resolve": True,
            "must_not_drive_chapter_plot": True,
            "special_note": special_note,
            "raw_unresolved": d
        }

        entries.append(entry)

    summary_from_file = {}
    if isinstance(unresolved_data, dict) and isinstance(unresolved_data.get("summary"), dict):
        summary_from_file = unresolved_data["summary"]

    computed_summary = {
        "num_items": len(entries),
        "all_items_enter_phase3": all(x.get("should_enter_phase3", True) for x in entries),
        "context_status_counter": {},
        "kg_hit_items": 0,
        "limited_or_no_context_items": 0,
        "special_notes": []
    }

    for x in entries:
        status = str(x.get("context_status", "") or "unknown")
        computed_summary["context_status_counter"][status] = (
            computed_summary["context_status_counter"].get(status, 0) + 1
        )

        trace = x.get("trace", {})
        retrieval_status = trace.get("retrieval_status", {}) if isinstance(trace, dict) else {}
        if retrieval_status.get("has_kg_hit"):
            computed_summary["kg_hit_items"] += 1

        if "limited" in status.lower() or "no_context" in status.lower():
            computed_summary["limited_or_no_context_items"] += 1

        if x.get("special_note"):
            computed_summary["special_notes"].append({
                "unresolved_id": x.get("unresolved_id"),
                "unresolved_text": x.get("unresolved_text"),
                "note": x.get("special_note")
            })

    return entries, {
        "from_file": summary_from_file,
        "computed": computed_summary
    }


# =========================
# Build packages
# =========================

def build_phase3_packages(config: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    project_root = Path(config["project_root"])
    input_files = config["input_files"]

    outline_path = resolve_json_input(
        make_abs_path(project_root, input_files["outline"]),
        "outline"
    )
    story_bible_path = resolve_json_input(
        make_abs_path(project_root, input_files["story_bible"]),
        "story_bible"
    )
    memory_path = resolve_json_input(
        make_abs_path(project_root, input_files["verified_memory"]),
        "verified_memory"
    )
    unresolved_path = resolve_json_input(
        make_abs_path(project_root, input_files["unresolved_context"]),
        "unresolved_context"
    )

    print("[INFO] Resolved input files:")
    print(f"  outline:          {outline_path}")
    print(f"  story_bible:      {story_bible_path}")
    print(f"  verified_memory:  {memory_path}")
    print(f"  unresolved:       {unresolved_path}")

    outline_data = load_json(outline_path)
    story_bible_data = load_json(story_bible_path)
    memory_data = load_json(memory_path)
    unresolved_data = load_json(unresolved_path)

    chapters = extract_chapters(outline_data)

    strong_memory, weak_memory = extract_memory_entries(memory_data)
    unresolved_entries, unresolved_summary = normalize_unresolved_entries(unresolved_data)

    settings = config.get("package_settings", {})

    max_strong = parse_limit(
        settings.get("max_strong_memory_per_chapter", "unlimited"),
        default=None
    )
    max_weak = parse_limit(
        settings.get("max_weak_memory_per_chapter", "unlimited"),
        default=None
    )
    max_unresolved = parse_limit(
        settings.get("max_unresolved_per_chapter", "unlimited"),
        default=None
    )
    max_story_items = parse_limit(
        settings.get("max_story_bible_items_per_section", "unlimited"),
        default=None
    )

    packaged_chapters = []
    all_missing_strong_ids: Dict[str, List[str]] = {}
    all_missing_weak_ids: Dict[str, List[str]] = {}

    main_event_weak_policy_violations: Dict[str, List[str]] = {}

    for ch in chapters:
        related_memory_ids = extract_related_memory_ids_from_chapter(ch)

        # Scheme B validation:
        # main_events should not contain weak memory ids.
        if related_memory_ids.get("main_event_weak"):
            main_event_weak_policy_violations[ch["chapter_id"]] = related_memory_ids["main_event_weak"]

        story_constraints = simplify_story_bible_for_chapter(
            story_bible_data,
            ch,
            max_items_per_section=max_story_items
        )

        selected_strong, missing_strong = select_memory_for_chapter(
            ch,
            strong_memory,
            max_items=max_strong,
            preferred_ids=related_memory_ids["strong"]
        )

        # Scheme B:
        # Weak memory must come only from continuation_detail_candidates.
        selected_weak, missing_weak = select_memory_for_chapter(
            ch,
            weak_memory,
            max_items=max_weak,
            preferred_ids=related_memory_ids["weak"]
        )

        if missing_strong:
            all_missing_strong_ids[ch["chapter_id"]] = missing_strong

        if missing_weak:
            all_missing_weak_ids[ch["chapter_id"]] = missing_weak

        chapter_package = {
            "chapter_id": ch["chapter_id"],
            "chapter_index": ch["chapter_index"],
            "outline_unit_id": ch.get("outline_unit_id", ch["chapter_id"]),

            # Phase2 no-title design:
            # final chapter title is decided after Phase3 prose generation.
            "final_chapter_title": None,
            "phase2_outline_unit_note": (
                "This is a Phase2 ordered outline unit, not a finalized chapter title."
            ),

            "source_outline": ch["source_outline"],

            "story_bible_constraints": story_constraints,
            "story_bible_usage_rule": {
                "scope": "chapter_matched_subset",
                "hard_limit": max_story_items is not None,
                "limit_value": max_story_items,
                "instruction": (
                    "Use relevant Story Bible facts naturally. "
                    "Do not force all matched items into prose."
                )
            },

            "related_memory_ids_from_outline": {
                "main_event_strong": related_memory_ids["main_event_strong"],
                "main_event_weak_policy_violation": related_memory_ids["main_event_weak"],
                "detail_strong": related_memory_ids["detail_strong"],
                "detail_weak": related_memory_ids["detail_weak"],

                "strong_all": related_memory_ids["strong"],

                # Scheme B:
                # weak ids allowed for Phase3 input are only detail_weak.
                "weak_allowed_detail_only": related_memory_ids["weak"],
            },

            "strong_memory": selected_strong,
            "weak_memory": selected_weak,

            "memory_usage_rules": {
                "strong_memory": {
                    "role": "content_consistency_constraint",
                    "allowed_scope": [
                        "main_events",
                        "continuation_detail_candidates",
                        "chapter_consistency_notes"
                    ],
                    "hard_limit": max_strong is not None,
                    "limit_value": max_strong,
                    "must_follow": True,
                    "instruction": (
                        "All explicitly linked strong memory is available. "
                        "Use it as content consistency constraints."
                    )
                },
                "weak_memory": {
                    "role": "optional_local_detail",
                    "allowed_scope": [
                        "continuation_detail_candidates"
                    ],
                    "hard_limit": max_weak is not None,
                    "limit_value": max_weak,
                    "must_not_drive_main_events": True,
                    "must_not_change_event_order": True,
                    "must_not_create_new_main_plot": True,
                    "must_not_override_strong_memory": True,
                    "use_only_if_naturally_helpful_for_prose": True,
                    "instruction": (
                        "All explicitly linked weak memory is available, "
                        "but it must be used only as optional local detail."
                    )
                }
            },

            # IMPORTANT:
            # Do not attach unresolved items as chapter-driving material.
            # Unresolved is provided as global_unresolved_pool only.
            "unresolved_context_candidates": [],
            "unresolved_usage_rule": {
                "source": "global_unresolved_pool",
                "role": "optional_auxiliary_context",
                "hard_limit_per_chapter": max_unresolved is not None,
                "limit_value": max_unresolved,
                "all_unresolved_available_globally": True,
                "use_only_if_naturally_relevant_to_current_outline": True,
                "must_not_drive_chapter_plot": True,
                "must_not_change_event_order": True,
                "must_not_resolve_without_outline_support": True,
                "must_not_force_usage": True
            },

            "chapter_generation_rules": {
                "must_follow_outline": True,
                "must_preserve_event_order": True,
                "main_events_are_core_outline": True,
                "continuation_detail_candidates_are_optional": True,
                "must_not_create_new_main_plot": True,

                "strong_memory_must_be_respected": True,
                "weak_memory_detail_only": True,
                "weak_memory_must_not_drive_main_events": True,

                "story_bible_available_without_hard_limit": max_story_items is None,
                "story_bible_must_be_used_reasonably": True,

                "unresolved_available_without_hard_limit": max_unresolved is None,
                "unresolved_must_be_used_reasonably": True,

                "final_chapter_title_should_be_generated_after_prose": True,

                "must_not_resolve_unrelated_unresolved": True,
                "must_not_force_unresolved_usage": True,
                "must_not_treat_unresolved_as_solved": True,
                "must_not_use_limited_context_as_main_plot": True,
                "must_output_json": True
            }
        }

        packaged_chapters.append(chapter_package)

    packages = {
        "phase": "phase3",
        "condition": config.get("condition", "C"),
        "run_id": config.get("run_id", "run_001"),

        "description": (
            "Phase3 C-only prose generation input packages. "
            "The main generation source is the Phase2 C no-title outline. "
            "The Phase2 chapters are ordered outline units, not finalized titled chapters. "
            "Strong memory is attached as content consistency constraints without hard limit when config says unlimited. "
            "Weak memory is attached only as optional local detail from continuation_detail_candidates without hard limit when config says unlimited. "
            "Story Bible is available globally and chapter-matched constraints are not hard-limited when config says unlimited. "
            "Unresolved context is kept as a full global optional pool and must not drive chapter structure."
        ),

        "source_files": {
            "outline": str(outline_path),
            "story_bible": str(story_bible_path),
            "verified_memory": str(memory_path),
            "unresolved_context": str(unresolved_path)
        },

        "package_settings_resolved": {
            "max_strong_memory_per_chapter": max_strong,
            "max_weak_memory_per_chapter": max_weak,
            "max_unresolved_per_chapter": max_unresolved,
            "max_story_bible_items_per_section": max_story_items,
            "none_means_unlimited": True
        },

        "global_generation_rules": {
            "main_source": "Phase2 C no-title outline",
            "outline_units_are_not_final_chapter_titles": True,
            "final_chapter_titles_are_generated_after_phase3_prose": True,

            "main_events": "must be followed as the core outline",
            "continuation_detail_candidates": "optional local details for prose generation",

            "strong_memory": (
                "all explicitly linked strong memory is available and must be followed "
                "as content consistency constraints"
            ),
            "weak_memory": (
                "all explicitly linked weak memory is available only as optional local detail; "
                "must not drive main events, must not change event order, "
                "and must not create new main plot"
            ),
            "story_bible": (
                "full Story Bible is available as global background knowledge. "
                "Use relevant facts only; do not force all Story Bible facts into prose."
            ),
            "unresolved_context": (
                "all unresolved context is available as global optional auxiliary context only"
            ),
            "unresolved_context_policy": {
                "must_not_drive_chapter_plot": True,
                "must_not_change_outline_events": True,
                "use_only_if_naturally_relevant": True,
                "do_not_resolve_unless_outline_supports_it": True,
                "do_not_force_all_unresolved_into_chapters": True
            },

            "limited_context": "must not be expanded into a major plot",
            "style_note": (
                "Phase3 does not aim at final author-style alignment. "
                "Style optimization is reserved for Phase4."
            )
        },

        # Full Story Bible is kept globally so the later prompt builder can decide
        # what is reasonably relevant without losing information at input stage.
        "global_story_bible": story_bible_data,

        "global_unresolved_summary": unresolved_summary,
        "global_unresolved_pool": unresolved_entries,

        "chapters": packaged_chapters
    }

    summary = {
        "phase": "phase3",
        "condition": config.get("condition", "C"),
        "run_id": config.get("run_id", "run_001"),

        "resolved_input_files": packages["source_files"],
        "package_settings_resolved": packages["package_settings_resolved"],

        "num_outline_units": len(packaged_chapters),
        "num_chapters": len(packaged_chapters),  # kept for compatibility
        "num_strong_memory_total": len(strong_memory),
        "num_weak_memory_total": len(weak_memory),
        "num_unresolved_total": len(unresolved_entries),

        "story_bible_global_available": isinstance(story_bible_data, dict),
        "story_bible_global_top_level_keys": (
            list(story_bible_data.keys()) if isinstance(story_bible_data, dict) else []
        ),

        "missing_related_memory_ids": {
            "strong": all_missing_strong_ids,
            "weak": all_missing_weak_ids
        },

        "main_event_weak_policy_violations": main_event_weak_policy_violations,

        "per_chapter_summary": [
            {
                "chapter_id": ch["chapter_id"],
                "outline_unit_id": ch["outline_unit_id"],
                "chapter_index": ch["chapter_index"],
                "final_chapter_title": ch["final_chapter_title"],

                "num_events": len(ch["source_outline"].get("events", [])),
                "num_continuation_detail_candidates": len(
                    ch["source_outline"].get("continuation_detail_candidates", [])
                ),

                "num_strong_memory": len(ch["strong_memory"]),
                "num_weak_memory": len(ch["weak_memory"]),

                "num_main_event_strong_ids": len(
                    ch["related_memory_ids_from_outline"]["main_event_strong"]
                ),
                "num_detail_strong_ids": len(
                    ch["related_memory_ids_from_outline"]["detail_strong"]
                ),
                "num_detail_weak_ids": len(
                    ch["related_memory_ids_from_outline"]["detail_weak"]
                ),
                "num_main_event_weak_policy_violations": len(
                    ch["related_memory_ids_from_outline"]["main_event_weak_policy_violation"]
                ),

                "num_story_bible_constraint_sections": len(ch.get("story_bible_constraints", {})),
                "story_bible_constraint_item_counts": {
                    section: len(items) if isinstance(items, list) else 1
                    for section, items in ch.get("story_bible_constraints", {}).items()
                },

                "num_unresolved_candidates": len(ch["unresolved_context_candidates"]),
                "unresolved_policy": "global_pool_only",
                "weak_memory_policy": "detail_only"
            }
            for ch in packaged_chapters
        ],

        "notes": [
            "This script does not rerun Phase2.",
            "This script does not rerun KG-RAG.",
            "This script does not judge unresolved items as supported or unsupported.",
            "Phase2 C no-title outline is treated as ordered outline units, not finalized chapter titles.",
            "Final chapter titles should be generated after Phase3 prose generation.",
            "Main events are the core outline and must be followed.",
            "Continuation detail candidates are optional local details for prose generation.",
            "Strong memory is selected only by exact related_memory_ids from the outline and is not hard-limited when config says unlimited.",
            "Weak memory is selected only from continuation_detail_candidates and is not hard-limited when config says unlimited, but it must not drive main events.",
            "Story Bible is stored globally, and chapter-matched Story Bible constraints are not hard-limited when config says unlimited.",
            "Keyword-overlap fallback memory selection is disabled.",
            "Unresolved items are kept as a full global_unresolved_pool and must not drive chapter plot.",
            "The later prompt builder must instruct the model to use all available information reasonably and not force everything into prose."
        ]
    }

    return packages, summary


# =========================
# Main
# =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="phase3/config/phase3_config_C.json",
        help="Path to phase3 config json."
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

    for d in config.get("output_dirs", {}).values():
        make_abs_path(project_root, d).mkdir(parents=True, exist_ok=True)

    packages, summary = build_phase3_packages(config)

    all_output_path = make_abs_path(
        project_root,
        config["output_files"]["chapter_packages_all"]
    )
    summary_output_path = make_abs_path(
        project_root,
        config["output_files"]["build_summary"]
    )

    save_json(packages, all_output_path)
    save_json(summary, summary_output_path)

    chapter_dir = make_abs_path(
        project_root,
        config["output_dirs"]["chapter_packages"]
    )
    chapter_dir.mkdir(parents=True, exist_ok=True)

    for ch in packages["chapters"]:
        chapter_id = ch["chapter_id"]
        safe_id = re.sub(r"[^A-Za-z0-9_\-一-龥ぁ-んァ-ンー]", "_", chapter_id)
        chapter_path = chapter_dir / f"{safe_id}_input.json"
        save_json(ch, chapter_path)

    print("[DONE] Phase3 chapter packages built.")
    print(f"[OUT] All packages: {all_output_path}")
    print(f"[OUT] Summary:      {summary_output_path}")
    print(f"[OUT] Chapter dir:  {chapter_dir}")

    print("")
    print("[CHECK] Resolved package settings:")
    settings = summary["package_settings_resolved"]
    print(f"  max_strong_memory_per_chapter:       {settings['max_strong_memory_per_chapter']}")
    print(f"  max_weak_memory_per_chapter:         {settings['max_weak_memory_per_chapter']}")
    print(f"  max_unresolved_per_chapter:          {settings['max_unresolved_per_chapter']}")
    print(f"  max_story_bible_items_per_section:   {settings['max_story_bible_items_per_section']}")
    print("  None means unlimited.")

    print("")
    print("[CHECK] Expected key numbers:")
    print(f"  num_outline_units:     {summary['num_outline_units']}")
    print(f"  strong_memory_total:   {summary['num_strong_memory_total']}")
    print(f"  weak_memory_total:     {summary['num_weak_memory_total']}")
    print(f"  unresolved_total:      {summary['num_unresolved_total']}")

    print("")
    print("[CHECK] Story Bible:")
    print(f"  global_available:      {summary['story_bible_global_available']}")
    print(f"  top_level_keys:        {summary['story_bible_global_top_level_keys']}")

    print("")
    print("[CHECK] Scheme B:")
    if summary["main_event_weak_policy_violations"]:
        print("  [WARNING] main_event_weak_policy_violations found:")
        for ch_id, ids in summary["main_event_weak_policy_violations"].items():
            print(f"    {ch_id}: {ids}")
    else:
        print("  main_event_weak_policy_violations: none")

    print("")
    print("[CHECK] Per outline unit:")
    for row in summary["per_chapter_summary"]:
        print(
            f"  {row['chapter_id']}: "
            f"events={row['num_events']}, "
            f"details={row['num_continuation_detail_candidates']}, "
            f"strong={row['num_strong_memory']}, "
            f"weak={row['num_weak_memory']}, "
            f"story_sections={row['num_story_bible_constraint_sections']}, "
            f"main_event_weak_violations={row['num_main_event_weak_policy_violations']}, "
            f"unresolved_candidates={row['num_unresolved_candidates']}"
        )


if __name__ == "__main__":
    main()