import json
from pathlib import Path
from collections import Counter

from phase2_config import (
    REQUIRED_MEMORY_PATH,
    OUTLINE_DIR,
    EVAL_DIR,
    EXPERIMENTS,
    ensure_output_dirs,
)


# =========================
# Basic utilities
# =========================

def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_memory_list(data):
    """
    Normalize memory file format.

    Supported:
    1. {"count": ..., "memory": [...]}
    2. [...]
    """
    if isinstance(data, dict) and "memory" in data:
        return data["memory"]

    if isinstance(data, list):
        return data

    raise ValueError("Unknown memory file format. Expected dict with 'memory' or list.")


# =========================
# Memory index
# =========================

def build_memory_index(memory_items):
    memory_by_id = {}
    strong_ids = set()
    weak_ids = set()
    item_type_by_id = {}

    for item in memory_items:
        memory_id = item.get("memory_id")
        if not memory_id:
            continue

        memory_by_id[memory_id] = item
        item_type_by_id[memory_id] = item.get("item_type")

        if item.get("memory_strength") == "strong":
            strong_ids.add(memory_id)
        elif item.get("memory_strength") == "weak":
            weak_ids.add(memory_id)

    return {
        "memory_by_id": memory_by_id,
        "all_ids": set(memory_by_id.keys()),
        "strong_ids": strong_ids,
        "weak_ids": weak_ids,
        "item_type_by_id": item_type_by_id,
    }


# =========================
# Outline schema check
# =========================

FORBIDDEN_SCHEMA_KEYS = {
    "foreshadowing_to_resolve",
    "resolved_foreshadowing",

    # Phase2 no-title design:
    # These fields must not appear in Phase2 outline.
    "chapter_title",
    "final_chapter_title",
    "chapter_name",
    "outline_title",
}


def find_forbidden_schema_keys(obj, path="$"):
    """
    Recursively find schema keys that must not appear in Phase2 no-title outline.
    """
    hits = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            current_path = f"{path}.{key}"

            if key in FORBIDDEN_SCHEMA_KEYS:
                hits.append(current_path)

            hits.extend(find_forbidden_schema_keys(value, current_path))

    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_forbidden_schema_keys(item, f"{path}[{idx}]"))

    return hits


def validate_related_memory_ids(related, context, errors):
    """
    Validate related_memory_ids field.

    Expected:
    {
      "strong": [],
      "weak": []
    }
    """
    if not isinstance(related, dict):
        errors.append({
            **context,
            "error": "related_memory_ids is not dict",
        })
        return

    if "strong" not in related:
        errors.append({
            **context,
            "error": "related_memory_ids.strong missing",
        })
    elif not isinstance(related.get("strong"), list):
        errors.append({
            **context,
            "error": "related_memory_ids.strong is not list",
        })

    if "weak" not in related:
        errors.append({
            **context,
            "error": "related_memory_ids.weak missing",
        })
    elif not isinstance(related.get("weak"), list):
        errors.append({
            **context,
            "error": "related_memory_ids.weak is not list",
        })


def validate_outline_schema(outline):
    """
    Validate Phase2 no-title outline schema.

    Phase2 no-title design:
    - Does not use unresolved_mentions
    - Does not evaluate formal foreshadowing resolution
    - Must not contain foreshadowing_to_resolve
    - Must not contain resolved_foreshadowing
    - Must not contain chapter_title or final title fields
    - Uses chapters as ordered outline units, not finalized titled chapters
    - Uses continuation_detail_candidates as optional small details for Phase3 prose generation
    """
    if not isinstance(outline, dict):
        return {
            "missing_top_fields": [],
            "forbidden_schema_keys": [],
            "chapter_errors": [{
                "error": "outline is not a JSON object",
            }],
            "is_schema_valid_basic": False,
        }

    required_top_fields = [
        "overall_direction",
        "outline_summary",
        "chapters",
        "global_consistency_notes",
        "global_continuation_detail_notes",
        "unused_important_memory_ids",
    ]

    missing_top_fields = [
        field for field in required_top_fields
        if field not in outline
    ]

    forbidden_schema_keys = find_forbidden_schema_keys(outline)

    chapters = outline.get("chapters", [])
    chapter_errors = []

    if not isinstance(chapters, list):
        chapter_errors.append({
            "error": "chapters is not list",
        })
        chapters = []

    required_chapter_fields = [
        "chapter_id",
        "chapter_goal",
        "main_events",
        "conflict_or_turning_point",
        "continuation_detail_candidates",
        "chapter_consistency_notes",
    ]

    required_event_fields = [
        "event_id",
        "event_summary",
        "event_role",
        "characters",
        "related_memory_ids",
    ]

    required_detail_fields = [
        "detail",
        "planned_use",
        "detail_type",
        "related_memory_ids",
    ]

    for chapter_index, chapter in enumerate(chapters):
        if not isinstance(chapter, dict):
            chapter_errors.append({
                "chapter_index": chapter_index,
                "error": "chapter is not dict",
            })
            continue

        chapter_id = chapter.get("chapter_id", f"chapter_index_{chapter_index}")

        for field in required_chapter_fields:
            if field not in chapter:
                chapter_errors.append({
                    "chapter_id": chapter_id,
                    "error": f"missing chapter field: {field}",
                })

        main_events = chapter.get("main_events", [])
        if not isinstance(main_events, list):
            chapter_errors.append({
                "chapter_id": chapter_id,
                "error": "main_events is not list",
            })
            main_events = []

        for event_index, event in enumerate(main_events):
            if not isinstance(event, dict):
                chapter_errors.append({
                    "chapter_id": chapter_id,
                    "event_index": event_index,
                    "error": "event is not dict",
                })
                continue

            event_id = event.get("event_id", f"{chapter_id}_event_index_{event_index}")

            for field in required_event_fields:
                if field not in event:
                    chapter_errors.append({
                        "chapter_id": chapter_id,
                        "event_id": event_id,
                        "error": f"missing event field: {field}",
                    })

            validate_related_memory_ids(
                event.get("related_memory_ids", {}),
                {
                    "chapter_id": chapter_id,
                    "event_id": event_id,
                    "location": "main_events",
                },
                chapter_errors,
            )

        detail_candidates = chapter.get("continuation_detail_candidates", [])
        if not isinstance(detail_candidates, list):
            chapter_errors.append({
                "chapter_id": chapter_id,
                "error": "continuation_detail_candidates is not list",
            })
            detail_candidates = []

        for detail_index, detail in enumerate(detail_candidates):
            if not isinstance(detail, dict):
                chapter_errors.append({
                    "chapter_id": chapter_id,
                    "detail_index": detail_index,
                    "error": "continuation_detail_candidate is not dict",
                })
                continue

            for field in required_detail_fields:
                if field not in detail:
                    chapter_errors.append({
                        "chapter_id": chapter_id,
                        "detail_index": detail_index,
                        "location": "continuation_detail_candidates",
                        "error": f"missing detail field: {field}",
                    })

            validate_related_memory_ids(
                detail.get("related_memory_ids", {}),
                {
                    "chapter_id": chapter_id,
                    "detail_index": detail_index,
                    "location": "continuation_detail_candidates",
                },
                chapter_errors,
            )

    return {
        "missing_top_fields": missing_top_fields,
        "forbidden_schema_keys": forbidden_schema_keys,
        "chapter_errors": chapter_errors,
        "is_schema_valid_basic": (
            not missing_top_fields
            and not forbidden_schema_keys
            and not chapter_errors
        ),
    }


# =========================
# Collect memory ids
# =========================

def normalize_id_list(value):
    if value is None:
        return []

    if isinstance(value, list):
        return [x for x in value if isinstance(x, str) and x.strip()]

    if isinstance(value, str) and value.strip():
        return [value.strip()]

    return []


def collect_memory_ids_from_related(related):
    strong = []
    weak = []

    if not isinstance(related, dict):
        return strong, weak

    strong.extend(normalize_id_list(related.get("strong")))
    weak.extend(normalize_id_list(related.get("weak")))

    return strong, weak


def collect_used_memory_ids(outline):
    """
    Collect memory ids from Phase2 no-title fields:
    - chapters[].main_events[].related_memory_ids
    - chapters[].continuation_detail_candidates[].related_memory_ids
    """
    strong_ids = []
    weak_ids = []

    usage_locations = []

    for chapter in outline.get("chapters", []):
        if not isinstance(chapter, dict):
            continue

        chapter_id = chapter.get("chapter_id")

        # main_events
        for event in chapter.get("main_events", []):
            if not isinstance(event, dict):
                continue

            event_id = event.get("event_id")
            strong, weak = collect_memory_ids_from_related(
                event.get("related_memory_ids", {})
            )

            strong_ids.extend(strong)
            weak_ids.extend(weak)

            for memory_id in strong:
                usage_locations.append({
                    "memory_id": memory_id,
                    "strength_slot": "strong",
                    "location": "main_events",
                    "chapter_id": chapter_id,
                    "event_id": event_id,
                })

            for memory_id in weak:
                usage_locations.append({
                    "memory_id": memory_id,
                    "strength_slot": "weak",
                    "location": "main_events",
                    "chapter_id": chapter_id,
                    "event_id": event_id,
                })

        # continuation_detail_candidates
        for detail_index, detail in enumerate(
            chapter.get("continuation_detail_candidates", [])
        ):
            if not isinstance(detail, dict):
                continue

            strong, weak = collect_memory_ids_from_related(
                detail.get("related_memory_ids", {})
            )

            strong_ids.extend(strong)
            weak_ids.extend(weak)

            for memory_id in strong:
                usage_locations.append({
                    "memory_id": memory_id,
                    "strength_slot": "strong",
                    "location": "continuation_detail_candidates",
                    "chapter_id": chapter_id,
                    "detail_index": detail_index,
                })

            for memory_id in weak:
                usage_locations.append({
                    "memory_id": memory_id,
                    "strength_slot": "weak",
                    "location": "continuation_detail_candidates",
                    "chapter_id": chapter_id,
                    "detail_index": detail_index,
                })

    return {
        "strong_ids_all_mentions": strong_ids,
        "weak_ids_all_mentions": weak_ids,
        "strong_ids_unique": sorted(set(strong_ids)),
        "weak_ids_unique": sorted(set(weak_ids)),
        "usage_locations": usage_locations,
    }


# =========================
# Eval metrics
# =========================

def evaluate_outline(exp_key, outline, memory_index):
    schema_result = validate_outline_schema(outline)
    used = collect_used_memory_ids(outline)

    strong_used = set(used["strong_ids_unique"])
    weak_used = set(used["weak_ids_unique"])
    all_used = strong_used | weak_used

    known_ids = memory_index["all_ids"]
    strong_available = memory_index["strong_ids"]
    weak_available = memory_index["weak_ids"]

    invalid_memory_ids = sorted(all_used - known_ids)

    strong_slot_contains_weak_ids = sorted(strong_used & weak_available)
    weak_slot_contains_strong_ids = sorted(weak_used & strong_available)

    chapters = outline.get("chapters", [])
    if not isinstance(chapters, list):
        chapters = []

    main_event_count = sum(
        len(ch.get("main_events", []))
        for ch in chapters
        if isinstance(ch, dict) and isinstance(ch.get("main_events", []), list)
    )

    continuation_detail_candidate_count = sum(
        len(ch.get("continuation_detail_candidates", []))
        for ch in chapters
        if isinstance(ch, dict)
        and isinstance(ch.get("continuation_detail_candidates", []), list)
    )

    unused_important_memory_ids = outline.get("unused_important_memory_ids", [])
    if not isinstance(unused_important_memory_ids, list):
        unused_important_memory_ids = []

    invalid_unused_important_memory_ids = sorted(
        set(unused_important_memory_ids) - known_ids
    )

    global_consistency_notes = outline.get("global_consistency_notes", [])
    if not isinstance(global_consistency_notes, list):
        global_consistency_notes = []

    global_continuation_detail_notes = outline.get(
        "global_continuation_detail_notes", []
    )
    if not isinstance(global_continuation_detail_notes, list):
        global_continuation_detail_notes = []

    # Experiment-specific rule checks
    experiment_rule_violations = []

    if exp_key == "exp_a":
        if strong_used or weak_used:
            experiment_rule_violations.append(
                "Experiment A should not use any memory_id."
            )

    if exp_key == "exp_b":
        if weak_used:
            experiment_rule_violations.append(
                "Experiment B should not use weak memory_id."
            )

    if exp_key == "exp_c":
    # Scheme B:
    # weak memory is allowed only in continuation_detail_candidates,
    # not in main_events.
        weak_in_main_events = []

        for loc in used["usage_locations"]:
            if (
               loc.get("strength_slot") == "weak"
               and loc.get("location") == "main_events"
           ):
               weak_in_main_events.append(loc)

        if weak_in_main_events:
            experiment_rule_violations.append(
            "Experiment C should not use weak memory_id in main_events. "
            "Weak memory is allowed only in continuation_detail_candidates."
            )
    
    

    item_type_counter_strong = Counter()
    item_type_counter_weak = Counter()

    for memory_id in strong_used:
        item_type = memory_index["item_type_by_id"].get(memory_id, "__UNKNOWN__")
        item_type_counter_strong[item_type] += 1

    for memory_id in weak_used:
        item_type = memory_index["item_type_by_id"].get(memory_id, "__UNKNOWN__")
        item_type_counter_weak[item_type] += 1

    result = {
        "exp_key": exp_key,
        "schema_validation": schema_result,
        "outline_completeness": {
            "has_overall_direction": bool(outline.get("overall_direction")),
            "has_outline_summary": bool(outline.get("outline_summary")),
            "outline_unit_count": len(chapters),
            "chapter_count": len(chapters),  # kept for compatibility
            "main_event_count": main_event_count,
            "continuation_detail_candidate_count": continuation_detail_candidate_count,
            "global_consistency_notes_count": len(global_consistency_notes),
            "global_continuation_detail_notes_count": len(
                global_continuation_detail_notes
            ),
        },
        "memory_utilization": {
            "available_strong_memory_count": len(strong_available),
            "available_weak_memory_count": len(weak_available),
            "used_strong_memory_unique_count": len(strong_used),
            "used_weak_memory_unique_count": len(weak_used),
            "used_strong_memory_rate": (
                len(strong_used) / len(strong_available)
                if strong_available else 0
            ),
            "used_weak_memory_rate": (
                len(weak_used) / len(weak_available)
                if weak_available else 0
            ),
            "used_strong_memory_ids": sorted(strong_used),
            "used_weak_memory_ids": sorted(weak_used),
            "strong_memory_item_type_counts": dict(item_type_counter_strong),
            "weak_memory_item_type_counts": dict(item_type_counter_weak),
        },
        "memory_id_traceability": {
            "invalid_memory_ids": invalid_memory_ids,
            "strong_slot_contains_weak_ids": strong_slot_contains_weak_ids,
            "weak_slot_contains_strong_ids": weak_slot_contains_strong_ids,
            "invalid_unused_important_memory_ids": invalid_unused_important_memory_ids,
            "usage_locations": used["usage_locations"],
        },
        "experiment_rule_check": {
            "violations": experiment_rule_violations,
            "is_valid_for_experiment_setting": len(experiment_rule_violations) == 0,
        },
        "weak_memory_effect_basic": {
            "weak_memory_used": len(weak_used) > 0,
            "weak_memory_used_count": len(weak_used),
            "note": (
                "This is only a basic automatic metric. "
                "Whether weak memory adds useful detail or noise requires semantic/manual analysis."
            ),
        },
        "phase2_design_note": {
            "unresolved_mentions_used": False,
            "formal_foreshadowing_evaluation": False,
            "formal_chapter_titles_generated": False,
            "chapters_are_outline_units": True,
            "continuation_detail_candidates_are": (
                "LLM-generated optional small details for later prose generation, "
                "not formal foreshadowing."
            ),
        },
    }

    return result


# =========================
# Main
# =========================

def main():
    ensure_output_dirs()

    required_data = load_json(REQUIRED_MEMORY_PATH)
    memory_items = get_memory_list(required_data)
    memory_index = build_memory_index(memory_items)

    summary = {
        "experiments": [],
        "available_memory": {
            "total": len(memory_index["all_ids"]),
            "strong": len(memory_index["strong_ids"]),
            "weak": len(memory_index["weak_ids"]),
        },
        "phase2_design_note": {
            "unresolved_mentions_used": False,
            "formal_foreshadowing_evaluation": False,
            "old_foreshadowing_fields_expected": False,
            "formal_chapter_titles_generated": False,
            "chapters_are_outline_units": True,
            "continuation_detail_candidates_used": True,
        },
    }

    for exp_key in ["exp_a", "exp_b", "exp_c"]:
        exp_config = EXPERIMENTS[exp_key]

        outline_path = OUTLINE_DIR / exp_config["outline_filename"]
        eval_path = EVAL_DIR / exp_config["eval_filename"]

        print("=" * 70)
        print(f"Evaluating {exp_key}: {exp_config['name']}")
        print(f"Outline: {outline_path}")

        outline = load_json(outline_path)
        eval_result = evaluate_outline(exp_key, outline, memory_index)

        save_json(eval_path, eval_result)

        summary["experiments"].append({
            "exp_key": exp_key,
            "name": exp_config["name"],
            "eval_path": str(eval_path),
            "schema_valid": eval_result["schema_validation"]["is_schema_valid_basic"],
            "outline_unit_count": eval_result["outline_completeness"]["outline_unit_count"],
            "chapter_count": eval_result["outline_completeness"]["chapter_count"],
            "main_event_count": eval_result["outline_completeness"]["main_event_count"],
            "continuation_detail_candidate_count": eval_result["outline_completeness"]["continuation_detail_candidate_count"],
            "used_strong_memory_unique_count": eval_result["memory_utilization"]["used_strong_memory_unique_count"],
            "used_weak_memory_unique_count": eval_result["memory_utilization"]["used_weak_memory_unique_count"],
            "used_strong_memory_rate": eval_result["memory_utilization"]["used_strong_memory_rate"],
            "used_weak_memory_rate": eval_result["memory_utilization"]["used_weak_memory_rate"],
            "invalid_memory_ids_count": len(
                eval_result["memory_id_traceability"]["invalid_memory_ids"]
            ),
            "strong_slot_contains_weak_ids_count": len(
                eval_result["memory_id_traceability"]["strong_slot_contains_weak_ids"]
            ),
            "weak_slot_contains_strong_ids_count": len(
                eval_result["memory_id_traceability"]["weak_slot_contains_strong_ids"]
            ),
            "forbidden_schema_keys_count": len(
                eval_result["schema_validation"]["forbidden_schema_keys"]
            ),
            "experiment_rule_valid": eval_result["experiment_rule_check"]["is_valid_for_experiment_setting"],
            "experiment_rule_violations": eval_result["experiment_rule_check"]["violations"],
        })

        print(f"Saved eval: {eval_path}")
        print(
            "Schema valid:",
            eval_result["schema_validation"]["is_schema_valid_basic"],
        )
        print(
            "Outline unit count:",
            eval_result["outline_completeness"]["outline_unit_count"],
        )
        print(
            "Main event count:",
            eval_result["outline_completeness"]["main_event_count"],
        )
        print(
            "Continuation detail candidate count:",
            eval_result["outline_completeness"]["continuation_detail_candidate_count"],
        )
        print(
            "Used strong:",
            eval_result["memory_utilization"]["used_strong_memory_unique_count"],
            "/",
            len(memory_index["strong_ids"]),
        )
        print(
            "Used weak:",
            eval_result["memory_utilization"]["used_weak_memory_unique_count"],
            "/",
            len(memory_index["weak_ids"]),
        )
        print(
            "Experiment rule valid:",
            eval_result["experiment_rule_check"]["is_valid_for_experiment_setting"],
        )

        if eval_result["schema_validation"]["forbidden_schema_keys"]:
            print("[WARNING] Forbidden schema keys found:")
            for hit in eval_result["schema_validation"]["forbidden_schema_keys"]:
                print(f"  - {hit}")

        if eval_result["schema_validation"]["chapter_errors"]:
            print("[WARNING] Chapter schema errors found:")
            for err in eval_result["schema_validation"]["chapter_errors"][:20]:
                print(f"  - {err}")

        if eval_result["memory_id_traceability"]["invalid_memory_ids"]:
            print("[WARNING] Invalid memory ids:")
            for mid in eval_result["memory_id_traceability"]["invalid_memory_ids"]:
                print(f"  - {mid}")

        print("-" * 70)

    summary_path = EVAL_DIR / "phase2_eval_count_summary.json"
    save_json(summary_path, summary)

    print("=" * 70)
    print(f"Saved summary: {summary_path}")
    print("Phase2 count evaluation finished.")


if __name__ == "__main__":
    main()