import argparse
import json
import os
import sys
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI


# =========================
# Basic utilities
# =========================

def load_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return f.read()


def save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def make_abs_path(project_root: Path, maybe_relative: str) -> Path:
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    return project_root / p


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-一-龥ぁ-んァ-ンー]", "_", name)


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def unique_keep_order(items: List[Any]) -> List[Any]:
    seen = set()
    result = []

    for x in items:
        key = json.dumps(x, ensure_ascii=False, sort_keys=True) if isinstance(x, dict) else str(x)

        if key in seen:
            continue

        seen.add(key)
        result.append(x)

    return result


def truncate_text(text: Any, max_chars: int = 4000) -> str:
    if text is None:
        return ""

    text = str(text).strip()

    if len(text) <= max_chars:
        return text

    return text[:max_chars] + "..."


# =========================
# OpenAI client
# =========================

def make_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")

    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. "
            "Please set it before running this script."
        )

    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)

    return OpenAI(api_key=api_key)


def call_llm(
    prompt: str,
    model: str,
    temperature: float,
    max_output_tokens: int
) -> str:
    client = make_openai_client()

    response = client.responses.create(
        model=model,
        input=prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    return response.output_text


# =========================
# JSON parsing
# =========================

def extract_json_from_text(text: str) -> Dict[str, Any]:
    """
    Robustly parse JSON from LLM output.

    Expected:
    - pure JSON object

    Fallback:
    - ```json ... ```
    - first { ... last }
    """
    text = text.strip()

    # Case 1: direct JSON
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError("Parsed JSON is not an object.")
    except json.JSONDecodeError:
        pass

    # Case 2: fenced JSON
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
            raise ValueError("Parsed fenced JSON is not an object.")
        except json.JSONDecodeError:
            pass

    # Case 3: first { to last }
    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
            raise ValueError("Parsed extracted JSON is not an object.")
        except json.JSONDecodeError:
            pass

    raise ValueError("Failed to parse JSON object from LLM output.")

# =========================
# Auto repair / normalization
# =========================

SELF_CHECK_KEYS = [
    "outline_order_preserved",
    "main_events_all_covered",
    "no_major_new_plot_added",
    "strong_memory_respected",
    "weak_memory_used_only_as_detail",
    "weak_memory_did_not_drive_main_events",
    "story_bible_used_reasonably",
    "unresolved_not_forced",
    "unresolved_not_resolved_without_support",
    "continuity_with_previous_story_state",
    "final_title_based_on_generated_text",
]


def normalize_generated_chapter(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Light auto-repair for generated chapter JSON.

    Purpose:
    - Do not stop the whole sequential pipeline only because the model forgot
      metadata fields such as self_check.
    - Do not invent story content.
    - Add warnings so the user can inspect the output manually.

    This is engineering robustness, not dynamic memory update.
    """
    if not isinstance(data, dict):
        raise ValueError("Generated chapter must be a dict.")

    auto_warnings = []

    # used_information is useful but not story content.
    if "used_information" not in data or not isinstance(data.get("used_information"), dict):
        data["used_information"] = {
            "used_strong_memory_ids": [],
            "used_weak_memory_ids": [],
            "used_story_bible_items_summary": [],
            "used_unresolved_ids": []
        }
        auto_warnings.append(
            "used_information was missing or invalid and was auto-filled with empty lists."
        )

    # self_check is metadata. If missing, auto-fill with None and warnings.
    if "self_check" not in data or not isinstance(data.get("self_check"), dict):
        data["self_check"] = {key: None for key in SELF_CHECK_KEYS}
        data["self_check"]["warnings"] = [
            "self_check was missing and was auto-filled. Manual inspection is required."
        ]
        auto_warnings.append(
            "self_check was missing and was auto-filled. Manual inspection is required."
        )
    else:
        self_check = data["self_check"]

        for key in SELF_CHECK_KEYS:
            if key not in self_check:
                self_check[key] = None
                auto_warnings.append(
                    f"self_check.{key} was missing and was auto-filled as None."
                )

        warnings = self_check.get("warnings", [])
        if not isinstance(warnings, list):
            warnings = [str(warnings)]

        warnings.extend(auto_warnings)
        self_check["warnings"] = warnings

    return data

# =========================
# Validation
# =========================

def validate_generated_chapter(data: Dict[str, Any], expected_chapter_id: str) -> Dict[str, Any]:
    errors = []
    warnings = []

    required_fields = [
        "phase",
        "condition",
        "run_id",
        "chapter_id",
        "outline_unit_id",
        "chapter_index",
        "final_chapter_title",
        "generated_text",
        "used_information",
        "chapter_summary",
        "important_generated_facts",
        "character_state_updates",
        "open_threads",
        "ending_state",
        "self_check",
    ]

    for field in required_fields:
        if field not in data:
            errors.append(f"Missing required field: {field}")

    if data.get("chapter_id") != expected_chapter_id:
        errors.append(
            f"chapter_id mismatch: expected {expected_chapter_id}, got {data.get('chapter_id')}"
        )

    generated_text = data.get("generated_text", "")
    if not isinstance(generated_text, str) or not generated_text.strip():
        errors.append("generated_text is empty or not string.")

    title = data.get("final_chapter_title", "")
    if not isinstance(title, str) or not title.strip():
        errors.append("final_chapter_title is empty or not string.")

    used_information = data.get("used_information", {})
    if used_information and not isinstance(used_information, dict):
        errors.append("used_information must be dict.")

    self_check = data.get("self_check", {})
    if self_check and not isinstance(self_check, dict):
        errors.append("self_check must be dict.")

    if isinstance(self_check, dict):
        for key in [
            "outline_order_preserved",
            "main_events_all_covered",
            "no_major_new_plot_added",
            "strong_memory_respected",
            "weak_memory_used_only_as_detail",
            "weak_memory_did_not_drive_main_events",
            "story_bible_used_reasonably",
            "unresolved_not_forced",
            "unresolved_not_resolved_without_support",
            "continuity_with_previous_story_state",
            "final_title_based_on_generated_text",
        ]:
            if self_check.get(key) is False:
                warnings.append(f"self_check.{key} is False")

        model_warnings = self_check.get("warnings", [])
        if isinstance(model_warnings, list) and model_warnings:
            warnings.extend([f"model_warning: {w}" for w in model_warnings])

    text_len = len(generated_text)
    if text_len < 1200:
        warnings.append(f"generated_text seems short for prose generation: {text_len} chars")
    if text_len > 3500:
        warnings.append(f"generated_text seems long: {text_len} chars")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "generated_text_length_chars": text_len,
    }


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


def update_story_state(
    previous_state: Dict[str, Any],
    generated_chapter: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Create new story_state after one generated chapter.

    This is a deterministic update using the metadata returned by the model.
    No second LLM call is used here.
    """
    new_state = dict(previous_state)

    completed = list(previous_state.get("completed_chapters", []))
    completed.append({
        "chapter_id": generated_chapter.get("chapter_id"),
        "outline_unit_id": generated_chapter.get("outline_unit_id"),
        "chapter_index": generated_chapter.get("chapter_index"),
        "final_chapter_title": generated_chapter.get("final_chapter_title"),
        "chapter_summary": generated_chapter.get("chapter_summary"),
        "ending_state": generated_chapter.get("ending_state"),
        "generated_at": now_iso(),
    })

    new_state["completed_chapters"] = completed
    new_state["state_type"] = f"story_state_after_{generated_chapter.get('chapter_id')}"

    old_summary = previous_state.get("current_story_summary", "")
    new_summary_piece = generated_chapter.get("chapter_summary", "")

    if old_summary and new_summary_piece:
        combined_summary = old_summary.rstrip() + "\n" + new_summary_piece.strip()
    else:
        combined_summary = old_summary or new_summary_piece

    new_state["current_story_summary"] = truncate_text(combined_summary, max_chars=6000)

    # Character states
    character_states = dict(previous_state.get("current_character_states", {}))
    updates = generated_chapter.get("character_state_updates", [])

    if isinstance(updates, list):
        for item in updates:
            if not isinstance(item, dict):
                continue

            character = item.get("character")
            state_update = item.get("state_update")

            if character and state_update:
                character_states[str(character)] = str(state_update)

    new_state["current_character_states"] = character_states

    # Important generated facts
    old_facts = previous_state.get("important_generated_facts", [])
    new_facts = generated_chapter.get("important_generated_facts", [])

    if not isinstance(old_facts, list):
        old_facts = []
    if not isinstance(new_facts, list):
        new_facts = []

    new_state["important_generated_facts"] = unique_keep_order(old_facts + new_facts)

    # Open threads
    old_threads = previous_state.get("open_threads", [])
    new_threads = generated_chapter.get("open_threads", [])

    if not isinstance(old_threads, list):
        old_threads = []
    if not isinstance(new_threads, list):
        new_threads = []

    new_state["open_threads"] = unique_keep_order(old_threads + new_threads)

    # Unresolved usage log
    old_unresolved_log = previous_state.get("unresolved_usage_log", [])
    if not isinstance(old_unresolved_log, list):
        old_unresolved_log = []

    used_info = generated_chapter.get("used_information", {})
    used_unresolved_ids = []

    if isinstance(used_info, dict):
        used_unresolved_ids = used_info.get("used_unresolved_ids", [])

    if not isinstance(used_unresolved_ids, list):
        used_unresolved_ids = []

    new_unresolved_log = list(old_unresolved_log)

    for unresolved_id in used_unresolved_ids:
        if not unresolved_id:
            continue

        new_unresolved_log.append({
            "chapter_id": generated_chapter.get("chapter_id"),
            "unresolved_id": unresolved_id,
            "usage_note": "Used in generated prose. Check generated chapter for details.",
            "generated_at": now_iso(),
        })

    new_state["unresolved_usage_log"] = unique_keep_order(new_unresolved_log)

    new_state["last_updated_at"] = now_iso()
    new_state["last_completed_chapter_id"] = generated_chapter.get("chapter_id")
    new_state["notes"] = [
        "This story_state was updated deterministically from the generated chapter JSON.",
        "Use this file as --story-state when building the next chapter prompt.",
        "Check generated chapter manually before continuing to the next outline unit."
    ]

    return new_state


# =========================
# Path helpers
# =========================

def resolve_config_path(config_arg: str) -> Path:
    config_path = Path(config_arg)

    if config_path.exists():
        return config_path

    alt = Path("D:/VS code/code/kenkyuu pshpsh8") / config_arg
    if alt.exists():
        return alt

    alt = Path("D:/VS code/code/kenkyuu") / config_arg
    if alt.exists():
        return alt

    raise FileNotFoundError(f"Config not found: {config_arg}")


def get_prompt_path(config: Dict[str, Any], chapter_id: str, prompt_arg: Optional[str]) -> Path:
    project_root = Path(config["project_root"])

    if prompt_arg:
        p = Path(prompt_arg)
        if not p.is_absolute():
            p = project_root / p
        return p

    output_dirs = config.get("output_dirs", {})
    prompt_dir = make_abs_path(
        project_root,
        output_dirs.get("prompts", "phase3/prompts/chapter_prompts")
    )

    return prompt_dir / f"{safe_filename(chapter_id)}_prompt.txt"


def get_output_paths(config: Dict[str, Any], chapter_id: str) -> Dict[str, Path]:
    project_root = Path(config["project_root"])
    output_dirs = config.get("output_dirs", {})

    raw_dir = make_abs_path(
        project_root,
        output_dirs.get("raw_responses", "phase3/outputs/C/run_001/raw_responses")
    )

    generated_dir = make_abs_path(
        project_root,
        output_dirs.get("generated_chapters", "phase3/outputs/C/run_001/generated_chapters")
    )

    merged_dir = make_abs_path(
        project_root,
        output_dirs.get("merged_output", "phase3/outputs/C/run_001")
    )

    story_state_dir = merged_dir / "story_state"

    safe_id = safe_filename(chapter_id)

    return {
        "raw_response": raw_dir / f"{safe_id}_raw.txt",
        "generated_json": generated_dir / f"{safe_id}_generated.json",
        "validation_json": generated_dir / f"{safe_id}_validation.json",
        "story_state_after": story_state_dir / f"story_state_after_{safe_id}.json",
        "merged_all": merged_dir / "phase3_C_generated_all.json",
        "generation_summary": merged_dir / "phase3_C_generation_summary.json",
        "log": merged_dir / "phase3_generate_log.json",
    }


# =========================
# Merge outputs
# =========================

def update_merged_outputs(
    merged_path: Path,
    generated_chapter: Dict[str, Any]
) -> Dict[str, Any]:
    if merged_path.exists():
        merged = load_json(merged_path)
    else:
        merged = {
            "phase": "phase3",
            "condition": "C",
            "run_id": "run_001",
            "generated_chapters": [],
        }

    chapters = merged.get("generated_chapters", [])
    if not isinstance(chapters, list):
        chapters = []

    chapter_id = generated_chapter.get("chapter_id")

    # Replace existing chapter if rerun.
    chapters = [
        ch for ch in chapters
        if isinstance(ch, dict) and ch.get("chapter_id") != chapter_id
    ]

    chapters.append(generated_chapter)

    chapters.sort(key=lambda x: int(x.get("chapter_index", 9999)))

    merged["generated_chapters"] = chapters
    merged["last_updated_at"] = now_iso()
    merged["generated_chapter_count"] = len(chapters)

    save_json(merged, merged_path)
    return merged


def update_generation_summary(
    summary_path: Path,
    generated_chapter: Dict[str, Any],
    validation: Dict[str, Any],
    prompt_path: Path,
    raw_path: Path,
    generated_path: Path,
    story_state_path: Path,
    model: str,
    temperature: float,
    max_output_tokens: int,
) -> Dict[str, Any]:
    if summary_path.exists():
        summary = load_json(summary_path)
    else:
        summary = {
            "phase": "phase3",
            "condition": "C",
            "run_id": "run_001",
            "chapters": [],
        }

    chapters = summary.get("chapters", [])
    if not isinstance(chapters, list):
        chapters = []

    chapter_id = generated_chapter.get("chapter_id")

    chapters = [
        ch for ch in chapters
        if isinstance(ch, dict) and ch.get("chapter_id") != chapter_id
    ]

    chapters.append({
        "chapter_id": chapter_id,
        "outline_unit_id": generated_chapter.get("outline_unit_id"),
        "chapter_index": generated_chapter.get("chapter_index"),
        "final_chapter_title": generated_chapter.get("final_chapter_title"),
        "generated_text_length_chars": validation.get("generated_text_length_chars"),
        "validation_valid": validation.get("valid"),
        "validation_errors": validation.get("errors", []),
        "validation_warnings": validation.get("warnings", []),
        "prompt_path": str(prompt_path),
        "raw_response_path": str(raw_path),
        "generated_json_path": str(generated_path),
        "story_state_after_path": str(story_state_path),
        "model": model,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "generated_at": now_iso(),
    })

    chapters.sort(key=lambda x: int(x.get("chapter_index", 9999)))

    summary["chapters"] = chapters
    summary["generated_chapter_count"] = len(chapters)
    summary["last_updated_at"] = now_iso()

    save_json(summary, summary_path)
    return summary


# =========================
# Main generation
# =========================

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
        help="Target chapter / outline unit id."
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional prompt path. If omitted, uses phase3/prompts/chapter_prompts/{chapter_id}_prompt.txt."
    )

    parser.add_argument(
        "--story-state",
        type=str,
        default=None,
        help="Previous story_state json. If omitted, initial story_state is used."
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model name."
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override temperature."
    )

    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Override max output tokens."
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not call LLM. Only check paths and prompt."
    )

    args = parser.parse_args()

    config_path = resolve_config_path(args.config)
    config = load_json(config_path)
    project_root = Path(config["project_root"])

    generation_settings = config.get("generation_settings", {})

    model = args.model or generation_settings.get("model", "gpt-4o-mini")
    temperature = (
        args.temperature
        if args.temperature is not None
        else float(generation_settings.get("temperature", 0.7))
    )
    max_output_tokens = (
        args.max_output_tokens
        if args.max_output_tokens is not None
        else int(generation_settings.get("max_output_tokens", 5000))
    )

    prompt_path = get_prompt_path(config, args.chapter_id, args.prompt)
    prompt = load_text(prompt_path)

    story_state_path = Path(args.story_state) if args.story_state else None
    if story_state_path and not story_state_path.is_absolute():
        story_state_path = project_root / story_state_path

    previous_story_state = load_story_state(story_state_path)

    output_paths = get_output_paths(config, args.chapter_id)

    print("=" * 70)
    print("[Phase3 Generate]")
    print(f"config:            {config_path}")
    print(f"chapter_id:        {args.chapter_id}")
    print(f"prompt:            {prompt_path}")
    print(f"prompt chars:      {len(prompt)}")
    print(f"story_state:       {story_state_path if story_state_path else 'initial_story_state'}")
    print(f"model:             {model}")
    print(f"temperature:       {temperature}")
    print(f"max_output_tokens: {max_output_tokens}")
    print("=" * 70)

    if args.dry_run:
        print("[DRY RUN] No LLM call made.")
        return

    raw_output = call_llm(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    save_text(raw_output, output_paths["raw_response"])
    print(f"[OUT] raw response: {output_paths['raw_response']}")

    parsed = extract_json_from_text(raw_output)
    parsed = normalize_generated_chapter(parsed)
    validation = validate_generated_chapter(parsed, expected_chapter_id=args.chapter_id)

    save_json(parsed, output_paths["generated_json"])
    save_json(validation, output_paths["validation_json"])

    print(f"[OUT] generated json: {output_paths['generated_json']}")
    print(f"[OUT] validation:     {output_paths['validation_json']}")

    if not validation["valid"]:
        print("[ERROR] Generated chapter validation failed.")
        for err in validation["errors"]:
            print(f"  - {err}")

        print("")
        print("Raw response was saved. Fix prompt or rerun generation.")
        sys.exit(1)

    new_story_state = update_story_state(
        previous_state=previous_story_state,
        generated_chapter=parsed,
    )

    save_json(new_story_state, output_paths["story_state_after"])
    print(f"[OUT] story_state:    {output_paths['story_state_after']}")

    merged = update_merged_outputs(
        merged_path=output_paths["merged_all"],
        generated_chapter=parsed,
    )
    print(f"[OUT] merged all:     {output_paths['merged_all']}")

    summary = update_generation_summary(
        summary_path=output_paths["generation_summary"],
        generated_chapter=parsed,
        validation=validation,
        prompt_path=prompt_path,
        raw_path=output_paths["raw_response"],
        generated_path=output_paths["generated_json"],
        story_state_path=output_paths["story_state_after"],
        model=model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    print(f"[OUT] gen summary:    {output_paths['generation_summary']}")

    log = {
        "generated_at": now_iso(),
        "config_path": str(config_path),
        "chapter_id": args.chapter_id,
        "prompt_path": str(prompt_path),
        "story_state_input_path": str(story_state_path) if story_state_path else None,
        "story_state_output_path": str(output_paths["story_state_after"]),
        "raw_response_path": str(output_paths["raw_response"]),
        "generated_json_path": str(output_paths["generated_json"]),
        "validation_json_path": str(output_paths["validation_json"]),
        "merged_all_path": str(output_paths["merged_all"]),
        "generation_summary_path": str(output_paths["generation_summary"]),
        "model": model,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "validation": validation,
        "merged_generated_chapter_count": merged.get("generated_chapter_count"),
        "summary_generated_chapter_count": summary.get("generated_chapter_count"),
    }

    save_json(log, output_paths["log"])
    print(f"[OUT] log:            {output_paths['log']}")

    print("")
    print("[DONE] Phase3 chapter generation finished.")
    print(f"  chapter_id: {parsed.get('chapter_id')}")
    print(f"  title:      {parsed.get('final_chapter_title')}")
    print(f"  text chars: {validation.get('generated_text_length_chars')}")

    if validation["warnings"]:
        print("")
        print("[WARNINGS]")
        for warning in validation["warnings"]:
            print(f"  - {warning}")

    print("")
    print("[NEXT]")
    print("1. Manually inspect generated chapter JSON.")
    print("2. If acceptable, build next prompt with:")
    print(
        f"   python phase3/scripts/phase3_prompt_builder.py "
        f"--config phase3/config/phase3_config_C.json "
        f"--chapter-id ch_02 "
        f"--story-state \"{output_paths['story_state_after']}\""
    )


if __name__ == "__main__":
    main()