import json
from pathlib import Path
from typing import Any, Dict, List


# =========================
# Paths
# =========================

BASE_DIR = Path(__file__).resolve().parent

UNRESOLVED_ROOT = BASE_DIR / "unresolved"

EXTRACT_INPUT_PATH = (
    UNRESOLVED_ROOT
    / "extract"
    / "unresolved_extracted_context.json"
)

PHASE3_INPUT_DIR = UNRESOLVED_ROOT / "phase3_input"
PHASE3_INPUT_DIR.mkdir(parents=True, exist_ok=True)

PHASE3_JSON_OUTPUT_PATH = (
    PHASE3_INPUT_DIR
    / "unresolved_candidates_for_generation.json"
)

PHASE3_PROMPT_OUTPUT_PATH = (
    PHASE3_INPUT_DIR
    / "unresolved_candidates_for_generation_prompt.txt"
)

PHASE3_SUMMARY_OUTPUT_PATH = (
    PHASE3_INPUT_DIR
    / "unresolved_candidates_for_generation_summary.json"
)


# =========================
# Settings
# =========================

MAX_CONTEXT_UNITS_PER_ITEM = 8


# =========================
# Basic utilities
# =========================

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def clean_text(text: str) -> str:
    return (text or "").strip()


def unique_keep_order_dicts(
    items: List[Dict[str, Any]],
    text_key: str = "text",
) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []

    for item in items:
        text = clean_text(item.get(text_key, ""))
        if not text:
            continue

        if text in seen:
            continue

        seen.add(text)
        out.append(item)

    return out


# =========================
# Normalization
# =========================

def normalize_location_from_context_unit(unit: Dict[str, Any]) -> Dict[str, Any]:
    source_type = unit.get("source_type")

    if source_type == "story_bible_evidence":
        return {
            "chapter": unit.get("chapter"),
            "title_or_section": unit.get("title"),
            "chunk_id": unit.get("chunk_id"),
        }

    return {
        "chapter": unit.get("chapter_title"),
        "title_or_section": unit.get("section"),
        "chunk_id": unit.get("chunk_id"),
    }


def normalize_story_bible_evidence(
    evidence_list: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    for ev in evidence_list:
        if not isinstance(ev, dict):
            continue

        text = clean_text(ev.get("text", ""))
        if not text:
            continue

        out.append({
            "chunk_id": ev.get("chunk_id"),
            "chapter": ev.get("chapter"),
            "title": ev.get("title"),
            "text": text,
        })

    return out


def build_selection_reason(unit: Dict[str, Any]) -> str:
    source_type = unit.get("source_type")
    labels = unit.get("context_labels", [])
    match_words = unit.get("match_words", [])

    if not isinstance(labels, list):
        labels = []

    if not isinstance(match_words, list):
        match_words = []

    if source_type == "story_bible_evidence":
        return "Original Story Bible evidence for this unresolved mention."

    reasons: List[str] = []

    if "unresolved_text_match" in labels:
        reasons.append("directly mentions the unresolved text")

    if "evidence_keyword_match" in labels:
        reasons.append("matches keywords from the original Story Bible evidence")

    if "context_hint_match" in labels:
        reasons.append("contains contextual hint words")

    if "top1_retrieved_chunk" in labels:
        reasons.append("comes from the top-1 retrieved chunk")
    elif "top3_retrieved_chunk" in labels:
        reasons.append("comes from a top-3 retrieved chunk")

    if match_words:
        reasons.append(
            "matched words: " + ", ".join(str(x) for x in match_words[:5])
        )

    if not reasons:
        return "Selected as nearby contextual information from retrieval."

    return "; ".join(reasons) + "."


def normalize_selected_context_units(
    selected_context_units: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []

    for index, unit in enumerate(selected_context_units, start=1):
        if not isinstance(unit, dict):
            continue

        text = clean_text(unit.get("text", ""))
        if not text:
            continue

        location = normalize_location_from_context_unit(unit)

        normalized.append({
            "context_id": f"context_{index:02d}",
            "text": text,
            "source_type": unit.get("source_type"),
            "source_rank": unit.get("source_rank"),
            "location": location,
            "reason": build_selection_reason(unit),
        })

    normalized = unique_keep_order_dicts(normalized, text_key="text")
    return normalized[:MAX_CONTEXT_UNITS_PER_ITEM]


# =========================
# Context status
# =========================

def classify_context_status(
    selected_context_count: int,
    has_kg_hit: bool,
) -> str:
    if selected_context_count <= 0:
        return "no_context"

    if selected_context_count <= 2:
        return "limited_context"

    if selected_context_count <= 5:
        if has_kg_hit:
            return "moderate_context_with_kg"
        return "moderate_context"

    if has_kg_hit:
        return "rich_context_with_kg"

    return "rich_context"


def build_generation_guidance(
    unresolved_text: str,
    context_status: str,
) -> Dict[str, Any]:
    guidance = {
        "role_in_phase3": (
            "Use this unresolved mention as contextual material for Phase3 prose generation."
        ),
        "use_policy": (
            "Treat the selected context as source-grounded background. "
            "Do not treat the unresolved mention as already resolved unless the Phase3 outline or later evidence explicitly supports it."
        ),
        "recommended_use": [
            "Use the original evidence to preserve continuity with the first half of the story.",
            "Use selected context units as hints for scene atmosphere, object references, character memory, or foreshadowing-like details.",
            "When generating prose, reintroduce or echo the unresolved mention naturally only when it fits the chapter outline.",
        ],
        "do_not": [
            "Do not invent a definitive answer to the unresolved mention without support.",
            "Do not force all unresolved mentions into the same chapter.",
            "Do not over-explain the mystery in narration.",
            "Do not treat retrieved context as final truth when it is only weakly related.",
        ],
    }

    if context_status == "limited_context":
        guidance["special_note"] = (
            f"'{unresolved_text}' has very limited source context. "
            "Use it carefully as a light reference rather than a major plot driver."
        )
    elif context_status == "no_context":
        guidance["special_note"] = (
            f"'{unresolved_text}' has no usable extracted context. "
            "It should only be used if the outline explicitly requires it."
        )
    elif "kg" in context_status:
        guidance["special_note"] = (
            f"'{unresolved_text}' has some KG-related retrieval support. "
            "The KG signal may be useful for connecting this unresolved mention with related story elements, "
            "but the prose generation should still rely on selected context text."
        )

    return guidance


# =========================
# Build Phase3 item
# =========================

def build_phase3_item(data: Dict[str, Any]) -> Dict[str, Any]:
    unresolved_id = data.get("unresolved_id")
    unresolved_text = clean_text(data.get("unresolved_text", ""))

    story_bible_evidence = data.get("story_bible_evidence", [])
    if not isinstance(story_bible_evidence, list):
        story_bible_evidence = []

    selected_context_units = data.get("selected_context_units", [])
    if not isinstance(selected_context_units, list):
        selected_context_units = []

    retrieval_status = data.get("retrieval_status", {})
    if not isinstance(retrieval_status, dict):
        retrieval_status = {}

    has_kg_hit = bool(retrieval_status.get("has_kg_hit", False))

    normalized_story_bible_evidence = normalize_story_bible_evidence(
        story_bible_evidence
    )

    selected_context_for_generation = normalize_selected_context_units(
        selected_context_units
    )

    context_status = classify_context_status(
        selected_context_count=len(selected_context_for_generation),
        has_kg_hit=has_kg_hit,
    )

    return {
        "unresolved_id": unresolved_id,
        "unresolved_text": unresolved_text,

        "should_enter_phase3": True,
        "context_status": context_status,

        "story_bible_evidence": normalized_story_bible_evidence,
        "selected_context_for_generation": selected_context_for_generation,

        "generation_guidance": build_generation_guidance(
            unresolved_text=unresolved_text,
            context_status=context_status,
        ),

        "trace": {
            "source_stage": data.get("phase"),
            "source_retrieve_file": data.get("source_retrieve_file"),
            "retrieval_method": data.get("retrieval_method"),
            "query_text": data.get("query_text"),
            "retrieval_status": retrieval_status,
            "counts": data.get("counts", {}),
        },
    }


# =========================
# Prompt text output
# =========================

def build_prompt_text_item(item: Dict[str, Any]) -> str:
    lines: List[str] = []

    unresolved_id = item.get("unresolved_id")
    unresolved_text = item.get("unresolved_text")
    context_status = item.get("context_status")

    lines.append(f"## {unresolved_id}: {unresolved_text}")
    lines.append(f"- context_status: {context_status}")
    lines.append("- should_enter_phase3: true")

    lines.append("")
    lines.append("### Original Story Bible evidence")

    story_bible_evidence = item.get("story_bible_evidence", [])
    if story_bible_evidence:
        for ev in story_bible_evidence:
            chapter = ev.get("chapter") or ""
            title = ev.get("title") or ""
            text = ev.get("text") or ""
            lines.append(f"- ({chapter} / {title}) {text}")
    else:
        lines.append("- No original Story Bible evidence found.")

    lines.append("")
    lines.append("### Selected context for generation")

    selected_context = item.get("selected_context_for_generation", [])
    if selected_context:
        for ctx in selected_context:
            ctx_id = ctx.get("context_id")
            text = ctx.get("text")
            location = ctx.get("location", {})
            chapter = location.get("chapter") or ""
            section = location.get("title_or_section") or ""
            source_type = ctx.get("source_type")
            lines.append(
                f"- [{ctx_id}] ({source_type}; {chapter} / {section}) {text}"
            )
    else:
        lines.append("- No selected context.")

    lines.append("")
    lines.append("### Generation policy")
    guidance = item.get("generation_guidance", {})
    lines.append(f"- {guidance.get('use_policy', '')}")

    special_note = guidance.get("special_note")
    if special_note:
        lines.append(f"- {special_note}")

    return "\n".join(lines)


def build_prompt_text(items: List[Dict[str, Any]]) -> str:
    lines: List[str] = []

    lines.append("# Unresolved Context for Phase3 Generation")
    lines.append("")
    lines.append(
        "Use the following unresolved mentions as source-grounded contextual material. "
        "These items are not final answers to the mysteries; they are continuity constraints and hints for prose generation."
    )
    lines.append("")

    for item in items:
        lines.append(build_prompt_text_item(item))
        lines.append("")

    return "\n".join(lines).strip() + "\n"


# =========================
# Summary
# =========================

def build_summary(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    status_counter: Dict[str, int] = {}
    kg_count = 0
    limited_count = 0

    for item in items:
        status = item.get("context_status", "unknown")
        status_counter[status] = status_counter.get(status, 0) + 1

        trace = item.get("trace", {})
        retrieval_status = trace.get("retrieval_status", {})
        if isinstance(retrieval_status, dict) and retrieval_status.get("has_kg_hit"):
            kg_count += 1

        if status in {"limited_context", "no_context"}:
            limited_count += 1

    return {
        "phase": "phase3-input-preparation",
        "source_stage": "phase2-unresolved-1-2-extract",
        "num_items": len(items),
        "all_items_enter_phase3": all(
            item.get("should_enter_phase3") is True
            for item in items
        ),
        "context_status_counter": status_counter,
        "kg_hit_items": kg_count,
        "limited_or_no_context_items": limited_count,
    }


# =========================
# Main
# =========================

def main() -> None:
    if not EXTRACT_INPUT_PATH.exists():
        raise FileNotFoundError(
            f"unresolved extracted context not found: {EXTRACT_INPUT_PATH}"
        )

    data = load_json(EXTRACT_INPUT_PATH)

    if not isinstance(data, dict):
        raise ValueError("Input JSON top-level must be dict.")

    results = data.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Input JSON must contain a list field: results")

    items: List[Dict[str, Any]] = []

    for result in results:
        if not isinstance(result, dict):
            continue

        item = build_phase3_item(result)
        items.append(item)

    summary = build_summary(items)

    output = {
        "phase": "phase3-input-preparation",
        "source_stage": "phase2-unresolved-1-2-extract",
        "source_file": str(EXTRACT_INPUT_PATH),
        "description": (
            "Clean Phase3 input for unresolved mentions. "
            "All unresolved mentions are kept. "
            "This file is for prose generation input preparation, not evidence judgement."
        ),
        "summary": summary,
        "items": items,
    }

    prompt_text = build_prompt_text(items)

    save_json(PHASE3_JSON_OUTPUT_PATH, output)
    save_json(PHASE3_SUMMARY_OUTPUT_PATH, summary)
    save_text(PHASE3_PROMPT_OUTPUT_PATH, prompt_text)

    print("[DONE] build unresolved Phase3 input")
    print(f"source : {EXTRACT_INPUT_PATH}")
    print(f"json   : {PHASE3_JSON_OUTPUT_PATH}")
    print(f"prompt : {PHASE3_PROMPT_OUTPUT_PATH}")
    print(f"summary: {PHASE3_SUMMARY_OUTPUT_PATH}")
    print(f"items  : {len(items)}")
    print(f"status : {summary['context_status_counter']}")


if __name__ == "__main__":
    main()