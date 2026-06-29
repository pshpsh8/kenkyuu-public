import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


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


def safe_cmd_part(x: str) -> str:
    if " " in x:
        return f'"{x}"'
    return x


def print_command(cmd: List[str]) -> None:
    print(" ".join(safe_cmd_part(str(x)) for x in cmd))


def chapter_num(chapter_id: str) -> int:
    try:
        return int(chapter_id.split("_")[-1])
    except Exception as e:
        raise ValueError(f"Invalid chapter_id format: {chapter_id}") from e


def make_chapter_id(num: int) -> str:
    return f"ch_{num:02d}"


def next_chapter_id(chapter_id: str) -> str:
    return make_chapter_id(chapter_num(chapter_id) + 1)


# =========================
# Config helpers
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


def get_project_root(config: Dict[str, Any]) -> Path:
    return Path(config["project_root"])


def get_merged_output_dir(config: Dict[str, Any]) -> Path:
    project_root = get_project_root(config)
    output_dirs = config.get("output_dirs", {})

    return make_abs_path(
        project_root,
        output_dirs.get("merged_output", "phase3/outputs/C/run_001")
    )


def get_generated_chapter_path(config: Dict[str, Any], chapter_id: str) -> Path:
    project_root = get_project_root(config)
    output_dirs = config.get("output_dirs", {})

    generated_dir = make_abs_path(
        project_root,
        output_dirs.get(
            "generated_chapters",
            "phase3/outputs/C/run_001/generated_chapters"
        )
    )

    return generated_dir / f"{chapter_id}_generated.json"


def get_validation_path(config: Dict[str, Any], chapter_id: str) -> Path:
    project_root = get_project_root(config)
    output_dirs = config.get("output_dirs", {})

    generated_dir = make_abs_path(
        project_root,
        output_dirs.get(
            "generated_chapters",
            "phase3/outputs/C/run_001/generated_chapters"
        )
    )

    return generated_dir / f"{chapter_id}_validation.json"


def get_story_state_after_path(config: Dict[str, Any], chapter_id: str) -> Path:
    merged_dir = get_merged_output_dir(config)

    return merged_dir / "story_state" / f"story_state_after_{chapter_id}.json"


def get_prepared_inputs_dir(config: Dict[str, Any]) -> Path:
    merged_dir = get_merged_output_dir(config)

    return merged_dir / "prepared_inputs"


def get_phase3_scripts_dir(config: Dict[str, Any]) -> Path:
    project_root = get_project_root(config)

    return project_root / "phase3" / "scripts"


def get_available_chapter_ids(config: Dict[str, Any]) -> List[str]:
    project_root = get_project_root(config)
    package_path = make_abs_path(
        project_root,
        config["output_files"]["chapter_packages_all"]
    )

    packages = load_json(package_path)
    chapters = packages.get("chapters", [])

    ids = [
        ch.get("chapter_id")
        for ch in chapters
        if isinstance(ch, dict) and ch.get("chapter_id")
    ]

    return ids


# =========================
# Prepared input detection
# =========================

def extract_chapter_num_from_prepared_input(path: Path) -> int:
    m = re.search(r"ch_(\d+)_prepared_input\.json$", path.name)

    if not m:
        return -1

    return int(m.group(1))


def detect_latest_prepared_input(config: Dict[str, Any]) -> Path:
    prepared_dir = get_prepared_inputs_dir(config)

    if not prepared_dir.exists():
        raise FileNotFoundError(
            f"prepared_inputs directory not found: {prepared_dir}\n"
            "Run phase3_prepare_next_input.py first."
        )

    candidates = list(prepared_dir.glob("ch_*_prepared_input.json"))
    candidates = [
        p for p in candidates
        if extract_chapter_num_from_prepared_input(p) > 0
    ]

    if not candidates:
        raise FileNotFoundError(
            f"No prepared input found in: {prepared_dir}\n"
            "Run phase3_prepare_next_input.py first."
        )

    candidates.sort(key=extract_chapter_num_from_prepared_input)

    return candidates[-1]


def resolve_prepared_input_path(
    config: Dict[str, Any],
    input_arg: Optional[str]
) -> Path:
    project_root = get_project_root(config)

    if input_arg:
        p = Path(input_arg)

        if not p.is_absolute():
            p = project_root / p

        if not p.exists():
            raise FileNotFoundError(f"prepared input not found: {p}")

        return p

    return detect_latest_prepared_input(config)


# =========================
# Subprocess runner
# =========================

def run_command(cmd: List[str], dry_run: bool = False) -> None:
    print("")
    print("[RUN]")
    print_command(cmd)

    if dry_run:
        print("[DRY RUN] command not executed.")
        return

    result = subprocess.run(cmd)

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed with return code {result.returncode}"
        )


# =========================
# Validation
# =========================

def check_validation(
    validation_path: Path,
    stop_on_warning: bool = False
) -> Dict[str, Any]:
    validation = load_json(validation_path)

    valid = validation.get("valid")
    errors = validation.get("errors", [])
    warnings = validation.get("warnings", [])

    print("")
    print("[VALIDATION]")
    print(f"  path:        {validation_path}")
    print(f"  valid:       {valid}")
    print(f"  errors:      {len(errors)}")
    print(f"  warnings:    {len(warnings)}")
    print(f"  text chars:  {validation.get('generated_text_length_chars')}")

    if not valid:
        raise RuntimeError(
            f"Validation failed: {validation_path}\n"
            f"errors={errors}"
        )

    if stop_on_warning and warnings:
        raise RuntimeError(
            f"Validation has warnings: {validation_path}\n"
            f"warnings={warnings}"
        )

    return validation


def check_generated_files(
    config: Dict[str, Any],
    chapter_id: str,
    stop_on_warning: bool = False
) -> Dict[str, Any]:
    generated_path = get_generated_chapter_path(config, chapter_id)
    validation_path = get_validation_path(config, chapter_id)
    story_state_path = get_story_state_after_path(config, chapter_id)

    if not generated_path.exists():
        raise FileNotFoundError(f"Generated chapter not found: {generated_path}")

    if not validation_path.exists():
        raise FileNotFoundError(f"Validation file not found: {validation_path}")

    # Check validation before checking story_state.
    # If generation failed validation, story_state is expected not to exist.
    validation = check_validation(
        validation_path=validation_path,
        stop_on_warning=stop_on_warning
    )

    if not story_state_path.exists():
        raise FileNotFoundError(
            f"Story state after chapter not found: {story_state_path}\n"
            f"This usually means phase3_generate.py failed before updating story_state."
        )

    print("")
    print("[OUTPUT CHECK]")
    print(f"  generated:   {generated_path}")
    print(f"  validation:  {validation_path}")
    print(f"  story_state: {story_state_path}")

    return validation


# =========================
# Core workflow
# =========================

def run_from_prepared_input(
    config_path: Path,
    config: Dict[str, Any],
    prepared_input_path: Path,
    model: Optional[str],
    temperature: Optional[float],
    max_output_tokens: int,
    stop_on_warning: bool,
    auto_prepare_next: bool,
    dry_run: bool,
) -> None:
    prepared = load_json(prepared_input_path)

    target_chapter_id = prepared.get("target_chapter_id")
    from_chapter_id = prepared.get("from_chapter_id")

    if not target_chapter_id:
        raise ValueError(
            f"target_chapter_id not found in prepared input: {prepared_input_path}"
        )

    source_files = prepared.get("source_files", {})
    previous_story_state = source_files.get("previous_story_state")

    if not previous_story_state:
        raise ValueError(
            f"source_files.previous_story_state not found in prepared input: {prepared_input_path}"
        )

    previous_story_state_path = Path(previous_story_state)

    if not previous_story_state_path.is_absolute():
        previous_story_state_path = get_project_root(config) / previous_story_state_path

    if not previous_story_state_path.exists():
        raise FileNotFoundError(
            f"previous story_state not found: {previous_story_state_path}"
        )

    scripts_dir = get_phase3_scripts_dir(config)

    prompt_builder_script = scripts_dir / "phase3_prompt_builder.py"
    generate_script = scripts_dir / "phase3_generate.py"
    prepare_next_script = scripts_dir / "phase3_prepare_next_input.py"

    if not prompt_builder_script.exists():
        raise FileNotFoundError(f"prompt_builder not found: {prompt_builder_script}")

    if not generate_script.exists():
        raise FileNotFoundError(f"generate script not found: {generate_script}")

    if not prepare_next_script.exists():
        raise FileNotFoundError(f"prepare_next_input not found: {prepare_next_script}")

    print("=" * 70)
    print("[Phase3 Run From Prepared Input]")
    print(f"prepared_input:       {prepared_input_path}")
    print(f"from_chapter_id:      {from_chapter_id}")
    print(f"target_chapter_id:    {target_chapter_id}")
    print(f"previous_story_state: {previous_story_state_path}")
    print("=" * 70)

    # 1. Build prompt for target chapter
    prompt_cmd = [
        sys.executable,
        str(prompt_builder_script),
        "--config",
        str(config_path),
        "--chapter-id",
        target_chapter_id,
        "--story-state",
        str(previous_story_state_path),
    ]

    run_command(prompt_cmd, dry_run=dry_run)

    # 2. Generate target chapter
    generate_cmd = [
        sys.executable,
        str(generate_script),
        "--config",
        str(config_path),
        "--chapter-id",
        target_chapter_id,
        "--story-state",
        str(previous_story_state_path),
        "--max-output-tokens",
        str(max_output_tokens),
    ]

    if model:
        generate_cmd.extend(["--model", model])

    if temperature is not None:
        generate_cmd.extend(["--temperature", str(temperature)])

    run_command(generate_cmd, dry_run=dry_run)

    if dry_run:
        print("")
        print("[DRY RUN DONE]")
        return

    # 3. Check outputs
    validation = check_generated_files(
        config=config,
        chapter_id=target_chapter_id,
        stop_on_warning=stop_on_warning
    )

    # 4. Auto prepare next input
    if auto_prepare_next:
        available_ids = get_available_chapter_ids(config)
        next_id = next_chapter_id(target_chapter_id)

        if next_id not in available_ids:
            print("")
            print("[AUTO PREPARE NEXT]")
            print(f"  No next chapter found in packages: {next_id}")
            print("  This may be the final outline unit.")
            return

        next_story_state_path = get_story_state_after_path(config, target_chapter_id)

        prepare_cmd = [
            sys.executable,
            str(prepare_next_script),
            "--config",
            str(config_path),
            "--from-chapter",
            target_chapter_id,
            "--to-chapter",
            next_id,
            "--story-state",
            str(next_story_state_path),
        ]

        run_command(prepare_cmd, dry_run=False)

        prepared_next_path = get_prepared_inputs_dir(config) / f"{next_id}_prepared_input.json"

        print("")
        print("[AUTO PREPARE NEXT DONE]")
        print(f"  next_chapter:   {next_id}")
        print(f"  prepared_input: {prepared_next_path}")

    print("")
    print("[DONE] Run from prepared input completed.")
    print(f"  generated chapter: {target_chapter_id}")
    print(f"  validation valid:  {validation.get('valid')}")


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
        "--input",
        type=str,
        default=None,
        help=(
            "Path to prepared input json. "
            "If omitted, the script automatically uses the latest ch_XX_prepared_input.json."
        )
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override for phase3_generate.py."
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional temperature override for phase3_generate.py."
    )

    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=5000,
        help="Max output tokens for phase3_generate.py."
    )

    parser.add_argument(
        "--stop-on-warning",
        action="store_true",
        help="Stop if validation has warnings."
    )

    parser.add_argument(
        "--no-auto-prepare-next",
        action="store_true",
        help="Do not automatically prepare the next chapter input after generation."
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them."
    )

    args = parser.parse_args()

    config_path = resolve_config_path(args.config)
    config = load_json(config_path)

    prepared_input_path = resolve_prepared_input_path(
        config=config,
        input_arg=args.input
    )

    run_from_prepared_input(
        config_path=config_path,
        config=config,
        prepared_input_path=prepared_input_path,
        model=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        stop_on_warning=args.stop_on_warning,
        auto_prepare_next=not args.no_auto_prepare_next,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()