import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


# =========================
# Basic utilities
# =========================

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


def chapter_num(chapter_id: str) -> int:
    """
    ch_01 -> 1
    ch_02 -> 2
    """
    try:
        return int(chapter_id.split("_")[-1])
    except Exception as e:
        raise ValueError(f"Invalid chapter_id format: {chapter_id}") from e


def make_chapter_id(num: int) -> str:
    return f"ch_{num:02d}"


def previous_chapter_id(chapter_id: str) -> str:
    n = chapter_num(chapter_id)

    if n <= 1:
        raise ValueError("ch_01 has no previous chapter.")

    return make_chapter_id(n - 1)


def next_chapter_id(chapter_id: str) -> str:
    n = chapter_num(chapter_id)
    return make_chapter_id(n + 1)


# =========================
# Config and package loading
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


def load_phase3_packages(
    config: Dict[str, Any],
    package_arg: Optional[str] = None
) -> Dict[str, Any]:
    project_root = Path(config["project_root"])

    if package_arg:
        package_path = Path(package_arg)

        if not package_path.is_absolute():
            package_path = project_root / package_path

    else:
        package_path = make_abs_path(
            project_root,
            config["output_files"]["chapter_packages_all"]
        )

    if not package_path.exists():
        raise FileNotFoundError(
            f"Phase3 chapter package file not found: {package_path}\n"
            f"Run phase3_build_inputs.py first."
        )

    packages = load_json(package_path)
    packages["_package_path"] = str(package_path)

    return packages


def find_chapter_package(packages: Dict[str, Any], chapter_id: str) -> Dict[str, Any]:
    chapters = packages.get("chapters", [])

    for ch in chapters:
        if isinstance(ch, dict) and ch.get("chapter_id") == chapter_id:
            return ch

    available = [
        ch.get("chapter_id")
        for ch in chapters
        if isinstance(ch, dict)
    ]

    raise ValueError(
        f"chapter_id not found in packages: {chapter_id}\n"
        f"Available chapters: {available}"
    )


def get_available_chapter_ids(packages: Dict[str, Any]) -> list:
    chapters = packages.get("chapters", [])

    ids = [
        ch.get("chapter_id")
        for ch in chapters
        if isinstance(ch, dict) and ch.get("chapter_id")
    ]

    return ids


# =========================
# Path helpers
# =========================

def get_merged_output_dir(config: Dict[str, Any]) -> Path:
    project_root = Path(config["project_root"])
    output_dirs = config.get("output_dirs", {})

    return make_abs_path(
        project_root,
        output_dirs.get("merged_output", "phase3/outputs/C/run_001")
    )


def infer_story_state_path(
    config: Dict[str, Any],
    from_chapter: str,
    story_state_arg: Optional[str]
) -> Path:
    project_root = Path(config["project_root"])

    if story_state_arg:
        p = Path(story_state_arg)

        if not p.is_absolute():
            p = project_root / p

        return p

    merged_dir = get_merged_output_dir(config)

    return merged_dir / "story_state" / f"story_state_after_{from_chapter}.json"


def get_prepared_input_path(
    config: Dict[str, Any],
    target_chapter_id: str,
    output_arg: Optional[str]
) -> Path:
    project_root = Path(config["project_root"])

    if output_arg:
        p = Path(output_arg)

        if not p.is_absolute():
            p = project_root / p

        return p

    merged_dir = get_merged_output_dir(config)

    return merged_dir / "prepared_inputs" / f"{safe_filename(target_chapter_id)}_prepared_input.json"


def detect_latest_story_state(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Auto-detect latest story_state_after_ch_XX.json.

    Zero-argument engineering mode:
    - Find latest story_state_after_ch_XX.json
    - latest completed chapter = ch_XX
    - next target chapter = ch_XX+1
    """
    merged_dir = get_merged_output_dir(config)
    story_state_dir = merged_dir / "story_state"

    if not story_state_dir.exists():
        raise FileNotFoundError(
            f"story_state directory not found: {story_state_dir}\n"
            "Generate ch_01 first, or provide --story-state manually."
        )

    candidates = list(story_state_dir.glob("story_state_after_ch_*.json"))

    if not candidates:
        raise FileNotFoundError(
            f"No story_state_after_ch_XX.json found in: {story_state_dir}\n"
            "Generate ch_01 first, or provide --story-state manually."
        )

    def extract_num(path: Path) -> int:
        m = re.search(r"story_state_after_ch_(\d+)\.json$", path.name)

        if not m:
            return -1

        return int(m.group(1))

    candidates = [p for p in candidates if extract_num(p) > 0]
    candidates.sort(key=extract_num)

    latest_path = candidates[-1]
    latest_num = extract_num(latest_path)

    from_chapter = make_chapter_id(latest_num)
    to_chapter = make_chapter_id(latest_num + 1)

    return {
        "story_state_path": latest_path,
        "from_chapter": from_chapter,
        "to_chapter": to_chapter,
    }


# =========================
# Compact metadata
# =========================

def summarize_chapter_package(chapter_package: Dict[str, Any]) -> Dict[str, Any]:
    source_outline = chapter_package.get("source_outline", {})
    related_ids = chapter_package.get("related_memory_ids_from_outline", {})

    events = source_outline.get("events", [])
    details = source_outline.get("continuation_detail_candidates", [])

    strong_memory = chapter_package.get("strong_memory", [])
    weak_memory = chapter_package.get("weak_memory", [])

    return {
        "chapter_id": chapter_package.get("chapter_id"),
        "outline_unit_id": chapter_package.get("outline_unit_id"),
        "chapter_index": chapter_package.get("chapter_index"),
        "final_chapter_title": chapter_package.get("final_chapter_title"),
        "outline_summary": source_outline.get("summary"),
        "outline_goal": (
            source_outline.get("chapter_goal")
            or source_outline.get("outline_unit_goal")
        ),
        "num_main_events": len(events) if isinstance(events, list) else 0,
        "num_continuation_details": len(details) if isinstance(details, list) else 0,
        "num_strong_memory": len(strong_memory) if isinstance(strong_memory, list) else 0,
        "num_weak_memory": len(weak_memory) if isinstance(weak_memory, list) else 0,
        "related_memory_ids_from_outline": related_ids,
    }


def summarize_story_state(story_state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "state_type": story_state.get("state_type"),
        "last_completed_chapter_id": story_state.get("last_completed_chapter_id"),
        "current_story_summary": story_state.get("current_story_summary"),
        "current_character_states": story_state.get("current_character_states", {}),
        "important_generated_facts": story_state.get("important_generated_facts", []),
        "open_threads": story_state.get("open_threads", []),
        "unresolved_usage_log": story_state.get("unresolved_usage_log", []),
    }


# =========================
# Prepared input builder
# =========================

def build_prepared_input(
    config: Dict[str, Any],
    packages: Dict[str, Any],
    story_state: Dict[str, Any],
    story_state_path: Path,
    from_chapter: str,
    to_chapter: str,
) -> Dict[str, Any]:
    target_chapter_package = find_chapter_package(packages, to_chapter)

    global_unresolved_pool = packages.get("global_unresolved_pool", [])
    global_unresolved_summary = packages.get("global_unresolved_summary", {})
    global_generation_rules = packages.get("global_generation_rules", {})

    package_path = packages.get("_package_path")

    prepared = {
        "phase": "phase3",
        "condition": packages.get("condition", "C"),
        "run_id": packages.get("run_id", "run_001"),
        "input_type": "prepared_generation_input",
        "created_at": now_iso(),

        "from_chapter_id": from_chapter,
        "target_chapter_id": to_chapter,

        "source_files": {
            "phase3_config": config.get("_config_path"),
            "chapter_packages_all": package_path,
            "previous_story_state": str(story_state_path),
        },

        "previous_story_state": story_state,

        "previous_story_state_summary": summarize_story_state(story_state),

        "target_chapter_summary": summarize_chapter_package(target_chapter_package),

        "target_generation_material": {
            "target_chapter_package": target_chapter_package,
            "global_generation_rules": global_generation_rules,
            "global_unresolved_summary": global_unresolved_summary,
            "global_unresolved_pool": global_unresolved_pool,
        },

        "generation_policy": {
            "main_source": "Phase2 C no-title outline",
            "previous_story_state_is_carryover_context": True,
            "target_outline_must_not_be_rewritten": True,
            "do_not_generate_new_outline": True,
            "do_not_perform_dynamic_memory_update": True,
            "do_not_extract_new_canonical_memory": True,
            "story_state_is_used_as_lightweight_context": True,
            "strong_memory_must_be_respected": True,
            "weak_memory_detail_only": True,
            "unresolved_optional_only": True,
            "final_chapter_title_generated_after_prose": True,
        },

        "recommended_next_step": {
            "description": (
                "Use this prepared input to build the target chapter prompt "
                "and generate the target chapter."
            ),
            "target_prompt_file": f"phase3/prompts/chapter_prompts/{to_chapter}_prompt.txt",
            "expected_generated_file": (
                f"phase3/outputs/C/run_001/generated_chapters/"
                f"{to_chapter}_generated.json"
            ),
            "expected_next_story_state": (
                f"phase3/outputs/C/run_001/story_state/"
                f"story_state_after_{to_chapter}.json"
            ),
        },

        "notes": [
            "This prepared input is an engineering intermediate state.",
            "It combines previous story_state and target chapter materials.",
            "It does not perform doctoral-level dynamic narrative memory update.",
            "The target chapter outline remains the Phase2 C outline unit.",
            "The previous story_state is used only as carryover context."
        ]
    }

    return prepared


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

    parser.add_argument(
        "--from-chapter",
        type=str,
        default=None,
        help=(
            "Previous generated chapter id, e.g. ch_01. "
            "If omitted in manual mode, inferred from --to-chapter."
        )
    )

    parser.add_argument(
        "--to-chapter",
        type=str,
        default=None,
        help=(
            "Target chapter id to prepare, e.g. ch_02. "
            "If omitted, the script auto-detects the latest story_state "
            "and prepares the next chapter."
        )
    )

    parser.add_argument(
        "--story-state",
        type=str,
        default=None,
        help=(
            "Path to previous story_state json. "
            "If omitted, inferred as story_state_after_{from_chapter}.json."
        )
    )

    parser.add_argument(
        "--packages",
        type=str,
        default=None,
        help="Optional path to phase3_C_chapter_packages.json."
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output path for prepared input json."
    )

    args = parser.parse_args()

    config_path = resolve_config_path(args.config)
    config = load_json(config_path)
    config["_config_path"] = str(config_path)

    packages = load_phase3_packages(config, args.packages)

    available_chapter_ids = get_available_chapter_ids(packages)

    # =========================
    # Determine from_chapter / to_chapter / story_state_path
    # =========================

    if args.to_chapter is None:
        # Engineering auto mode:
        # Directly running the script will prepare the next chapter
        # from the latest story_state_after_ch_XX.json.
        detected = detect_latest_story_state(config)

        from_chapter = detected["from_chapter"]
        to_chapter = detected["to_chapter"]
        story_state_path = detected["story_state_path"]

        print("[AUTO MODE]")
        print(f"  latest completed chapter: {from_chapter}")
        print(f"  next target chapter:      {to_chapter}")
        print(f"  detected story_state:     {story_state_path}")

    else:
        # Manual mode:
        # Useful for debugging or rerunning a specific transition.
        to_chapter = args.to_chapter

        if args.from_chapter:
            from_chapter = args.from_chapter
        else:
            from_chapter = previous_chapter_id(to_chapter)

        story_state_path = infer_story_state_path(
            config=config,
            from_chapter=from_chapter,
            story_state_arg=args.story_state,
        )

        print("[MANUAL MODE]")
        print(f"  from_chapter: {from_chapter}")
        print(f"  to_chapter:   {to_chapter}")
        print(f"  story_state:  {story_state_path}")

    # =========================
    # Safety checks
    # =========================

    if to_chapter not in available_chapter_ids:
        raise ValueError(
            f"Target chapter {to_chapter} is not available in Phase3 packages.\n"
            f"Available chapters: {available_chapter_ids}\n"
            f"If all chapters are already generated, no next prepared input is needed."
        )

    if not story_state_path.exists():
        raise FileNotFoundError(
            f"story_state file not found: {story_state_path}\n"
            f"Generate {from_chapter} first, or provide --story-state manually."
        )

    story_state = load_json(story_state_path)

    # Optional consistency warning
    last_completed = story_state.get("last_completed_chapter_id")
    if last_completed and last_completed != from_chapter:
        print("[WARNING]")
        print(
            f"  story_state.last_completed_chapter_id = {last_completed}, "
            f"but from_chapter = {from_chapter}"
        )
        print("  Continue, but please check whether this is intentional.")

    prepared = build_prepared_input(
        config=config,
        packages=packages,
        story_state=story_state,
        story_state_path=story_state_path,
        from_chapter=from_chapter,
        to_chapter=to_chapter,
    )

    output_path = get_prepared_input_path(
        config=config,
        target_chapter_id=to_chapter,
        output_arg=args.output,
    )

    save_json(prepared, output_path)

    print("")
    print("[DONE] Prepared generation input built.")
    print(f"  from_chapter: {from_chapter}")
    print(f"  to_chapter:   {to_chapter}")
    print(f"  story_state:  {story_state_path}")
    print(f"  output:       {output_path}")

    target_summary = prepared.get("target_chapter_summary", {})

    print("")
    print("[TARGET SUMMARY]")
    print(f"  outline_summary:          {target_summary.get('outline_summary')}")
    print(f"  outline_goal:             {target_summary.get('outline_goal')}")
    print(f"  num_main_events:          {target_summary.get('num_main_events')}")
    print(f"  num_continuation_details: {target_summary.get('num_continuation_details')}")
    print(f"  num_strong_memory:        {target_summary.get('num_strong_memory')}")
    print(f"  num_weak_memory:          {target_summary.get('num_weak_memory')}")

    print("")
    print("[NEXT]")
    print("Use this prepared input to build/generate the target chapter.")
    print("Next script will be: phase3_run_from_prepared_input.py")


if __name__ == "__main__":
    main()