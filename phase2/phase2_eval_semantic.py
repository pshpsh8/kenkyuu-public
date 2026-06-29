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


def save_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def get_memory_list(data):
    if isinstance(data, dict) and "memory" in data:
        return data["memory"]

    if isinstance(data, list):
        return data

    raise ValueError("Unknown memory file format.")


def shorten(text, max_chars=160):
    if text is None:
        return ""

    text = str(text).replace("\n", " ").strip()

    if len(text) <= max_chars:
        return text

    return text[:max_chars] + "..."


# =========================
# Memory index
# =========================

def build_memory_index(memory_items):
    memory_by_id = {}

    for item in memory_items:
        memory_id = item.get("memory_id")
        if memory_id:
            memory_by_id[memory_id] = item

    return memory_by_id


def format_memory_detail(memory_id, memory_by_id):
    item = memory_by_id.get(memory_id)

    if not item:
        return {
            "memory_id": memory_id,
            "found": False,
        }

    return {
        "memory_id": memory_id,
        "found": True,
        "item_type": item.get("item_type"),
        "memory_strength": item.get("memory_strength"),
        "memory_text": item.get("memory_text"),
        "selected_evidence_texts": item.get("selected_evidence_texts", []),
    }


# =========================
# Outline extraction
# =========================

def get_related_memory_ids(obj):
    related = obj.get("related_memory_ids", {})

    if not isinstance(related, dict):
        return [], []

    strong_ids = related.get("strong", [])
    weak_ids = related.get("weak", [])

    if not isinstance(strong_ids, list):
        strong_ids = []

    if not isinstance(weak_ids, list):
        weak_ids = []

    return strong_ids, weak_ids


def extract_chapter_overview(outline):
    """
    In the no-title Phase2 design, chapters are treated as ordered outline units.
    No chapter_title is expected.
    """
    chapters = []

    for ch in outline.get("chapters", []):
        chapters.append({
            "chapter_id": ch.get("chapter_id"),
            "chapter_goal": ch.get("chapter_goal"),
            "conflict_or_turning_point": ch.get("conflict_or_turning_point"),
            "main_event_count": len(ch.get("main_events", [])),
            "continuation_detail_candidate_count": len(
                ch.get("continuation_detail_candidates", [])
            ),
        })

    return chapters


def extract_main_events(outline):
    events = []

    for ch in outline.get("chapters", []):
        chapter_id = ch.get("chapter_id")

        for ev in ch.get("main_events", []):
            strong_ids, weak_ids = get_related_memory_ids(ev)

            events.append({
                "chapter_id": chapter_id,
                "event_id": ev.get("event_id"),
                "event_summary": ev.get("event_summary"),
                "event_role": ev.get("event_role"),
                "characters": ev.get("characters", []),
                "strong_memory_ids": strong_ids,
                "weak_memory_ids": weak_ids,
            })

    return events


def extract_continuation_detail_candidates(outline):
    """
    Extract continuation_detail_candidates.

    These are not foreshadowing.
    They are LLM-generated optional small details for later Phase3 prose generation.
    """
    details = []

    for ch in outline.get("chapters", []):
        chapter_id = ch.get("chapter_id")

        for idx, detail in enumerate(ch.get("continuation_detail_candidates", [])):
            strong_ids, weak_ids = get_related_memory_ids(detail)

            details.append({
                "chapter_id": chapter_id,
                "detail_index": idx,
                "detail": detail.get("detail"),
                "planned_use": detail.get("planned_use"),
                "detail_type": detail.get("detail_type"),
                "strong_memory_ids": strong_ids,
                "weak_memory_ids": weak_ids,
            })

    return details


# =========================
# Memory usage analysis
# =========================

def collect_weak_usage_details(outline, memory_by_id):
    """
    Collect weak memory usage in Experiment C.

    Phase2 no-title fields:
    - main_events
    - continuation_detail_candidates
    """
    usage = []

    for ev in extract_main_events(outline):
        for memory_id in ev["weak_memory_ids"]:
            usage.append({
                "location": "main_event",
                "chapter_id": ev["chapter_id"],
                "event_id": ev["event_id"],
                "event_summary": ev["event_summary"],
                "event_role": ev["event_role"],
                "memory": format_memory_detail(memory_id, memory_by_id),
            })

    for detail in extract_continuation_detail_candidates(outline):
        for memory_id in detail["weak_memory_ids"]:
            usage.append({
                "location": "continuation_detail_candidate",
                "chapter_id": detail["chapter_id"],
                "detail_index": detail["detail_index"],
                "detail": detail["detail"],
                "planned_use": detail["planned_use"],
                "detail_type": detail["detail_type"],
                "memory": format_memory_detail(memory_id, memory_by_id),
            })

    return usage


def collect_memory_frequency(outline):
    counter = Counter()

    for ev in extract_main_events(outline):
        for memory_id in ev["strong_memory_ids"]:
            counter[memory_id] += 1
        for memory_id in ev["weak_memory_ids"]:
            counter[memory_id] += 1

    for detail in extract_continuation_detail_candidates(outline):
        for memory_id in detail["strong_memory_ids"]:
            counter[memory_id] += 1
        for memory_id in detail["weak_memory_ids"]:
            counter[memory_id] += 1

    return counter


def collect_detail_type_counts(detail_candidates):
    counter = Counter()

    for item in detail_candidates:
        detail_type = item.get("detail_type") or "__MISSING__"
        counter[detail_type] += 1

    return dict(counter)


# =========================
# Risk flagging
# =========================

def flag_potential_risks(exp_key, outline, weak_usage_details):
    """
    Automatically flag potential risks for manual semantic inspection.

    Important:
    These are not errors.
    They are only checkpoints for manual analysis.
    """
    risks = []

    if exp_key != "exp_c":
        return risks

    chapters = outline.get("chapters", [])

    # The A/B/C comparison may have different outline-unit counts.
    # We flag C if it becomes structurally expanded.
    if len(chapters) > 6:
        risks.append({
            "risk_type": "structure_expansion",
            "message": (
                "Experiment C has more than 6 outline units. "
                "Check whether weak memory added useful structure or caused over-expansion."
            ),
            "outline_unit_count": len(chapters),
        })

    for item in weak_usage_details:
        memory = item.get("memory", {})
        memory_id = memory.get("memory_id")
        item_type = memory.get("item_type")
        location = item.get("location")

        if item_type == "event" and location == "main_event":
            risks.append({
                "risk_type": "weak_event_used_in_main_event",
                "memory_id": memory_id,
                "chapter_id": item.get("chapter_id"),
                "event_id": item.get("event_id"),
                "message": (
                    "Weak event memory is used in a main event. "
                    "Check whether it only adds local detail or drives key plot."
                ),
            })

        if item_type == "relation" and location == "main_event":
            risks.append({
                "risk_type": "weak_relation_used_in_main_event",
                "memory_id": memory_id,
                "chapter_id": item.get("chapter_id"),
                "event_id": item.get("event_id"),
                "message": (
                    "Weak relation memory is used in a main event. "
                    "Check whether the relation is used cautiously and does not create unsupported major causality."
                ),
            })

        if location == "continuation_detail_candidate":
            risks.append({
                "risk_type": "weak_memory_used_in_continuation_detail",
                "memory_id": memory_id,
                "chapter_id": item.get("chapter_id"),
                "detail_index": item.get("detail_index"),
                "message": (
                    "Weak memory is used in a continuation detail candidate. "
                    "This is usually acceptable, but check whether the detail remains optional and does not become a hard plot constraint."
                ),
            })

    return risks


# =========================
# Report building
# =========================

def build_text_report(analysis):
    lines = []

    lines.append("Phase2 Semantic / Manual Analysis Support Report")
    lines.append("=" * 70)
    lines.append("")
    lines.append("Design note:")
    lines.append(
        "- Phase2 does not use unresolved_mentions and does not evaluate formal foreshadowing resolution."
    )
    lines.append(
        "- Phase2 no-title design generates ordered outline units, not finalized titled chapters."
    )
    lines.append(
        "- continuation_detail_candidates are LLM-generated optional small details for later Phase3 prose generation."
    )
    lines.append(
        "- This report supports manual semantic comparison. It does not automatically judge story quality."
    )
    lines.append("")

    lines.append("[1. Overall Direction Comparison]")
    for exp_key in ["exp_a", "exp_b", "exp_c"]:
        exp = analysis["experiments"][exp_key]
        lines.append(f"\n## {exp_key}: {exp['name']}")
        lines.append(f"- Overall direction: {shorten(exp['overall_direction'], 500)}")
        lines.append(f"- Outline summary: {shorten(exp['outline_summary'], 500)}")
    lines.append("")

    lines.append("[2. Outline Unit Structure Comparison]")
    for exp_key in ["exp_a", "exp_b", "exp_c"]:
        exp = analysis["experiments"][exp_key]
        lines.append(f"\n## {exp_key}: {exp['name']}")
        for ch in exp["chapter_overview"]:
            lines.append(
                f"- {ch['chapter_id']} | "
                f"events={ch['main_event_count']} | "
                f"details={ch['continuation_detail_candidate_count']}"
            )
            lines.append(f"  goal: {shorten(ch['chapter_goal'], 220)}")
            lines.append(
                f"  turn: {shorten(ch['conflict_or_turning_point'], 220)}"
            )
    lines.append("")

    lines.append("[3. Memory Utilization Summary]")
    for exp_key in ["exp_a", "exp_b", "exp_c"]:
        exp = analysis["experiments"][exp_key]
        eval_summary = exp["eval_summary"]

        lines.append(f"\n## {exp_key}: {exp['name']}")
        lines.append(f"- outline_unit_count: {eval_summary['outline_unit_count']}")
        lines.append(f"- main_event_count: {eval_summary['main_event_count']}")
        lines.append(
            f"- continuation_detail_candidate_count: "
            f"{eval_summary['continuation_detail_candidate_count']}"
        )
        lines.append(
            f"- used_strong_memory_unique_count: "
            f"{eval_summary['used_strong_memory_unique_count']}"
        )
        lines.append(
            f"- used_weak_memory_unique_count: "
            f"{eval_summary['used_weak_memory_unique_count']}"
        )
        lines.append(
            f"- invalid_memory_ids_count: "
            f"{eval_summary['invalid_memory_ids_count']}"
        )
        lines.append(
            f"- experiment_rule_valid: "
            f"{eval_summary['experiment_rule_valid']}"
        )
    lines.append("")

    lines.append("[4. Continuation Detail Candidates]")
    for exp_key in ["exp_a", "exp_b", "exp_c"]:
        exp = analysis["experiments"][exp_key]
        lines.append(f"\n## {exp_key}: {exp['name']}")
        lines.append(f"- detail_type_counts: {exp['continuation_detail_type_counts']}")

        for item in exp["continuation_detail_candidates"][:12]:
            lines.append("")
            lines.append(
                f"- {item['chapter_id']} / detail_index={item['detail_index']} / "
                f"type={item.get('detail_type')}"
            )
            lines.append(f"  detail: {shorten(item.get('detail'), 240)}")
            lines.append(f"  planned_use: {shorten(item.get('planned_use'), 240)}")
            lines.append(
                f"  strong_memory_ids: {item.get('strong_memory_ids', [])}"
            )
            lines.append(
                f"  weak_memory_ids: {item.get('weak_memory_ids', [])}"
            )
    lines.append("")

    lines.append("[5. Experiment C Weak Memory Usage]")
    c_weak_usage = analysis["experiments"]["exp_c"]["weak_usage_details"]

    if not c_weak_usage:
        lines.append("- No weak memory was used in Experiment C.")
    else:
        for item in c_weak_usage:
            memory = item["memory"]
            lines.append("")
            lines.append(
                f"- memory_id: {memory.get('memory_id')} | "
                f"type={memory.get('item_type')} | "
                f"location={item.get('location')}"
            )

            if item.get("chapter_id"):
                lines.append(
                    f"  outline_unit: {item.get('chapter_id')}"
                )

            if item.get("event_id"):
                lines.append(f"  event_id: {item.get('event_id')}")

            if item.get("event_summary"):
                lines.append(
                    f"  event_summary: {shorten(item.get('event_summary'), 260)}"
                )

            if item.get("detail"):
                lines.append(f"  detail: {shorten(item.get('detail'), 260)}")

            if item.get("planned_use"):
                lines.append(
                    f"  planned_use: {shorten(item.get('planned_use'), 260)}"
                )

            lines.append(
                f"  memory_text: {shorten(memory.get('memory_text'), 260)}"
            )

            evidence = memory.get("selected_evidence_texts") or []
            if evidence:
                lines.append(f"  evidence: {shorten(evidence[0], 260)}")
    lines.append("")

    lines.append("[6. Most Frequently Used Memory IDs in B/C]")
    for exp_key in ["exp_b", "exp_c"]:
        exp = analysis["experiments"][exp_key]
        lines.append(f"\n## {exp_key}: {exp['name']}")
        for item in exp["top_memory_usage"]:
            memory = item["memory"]
            lines.append(
                f"- {memory.get('memory_id')} | count={item['count']} | "
                f"type={memory.get('item_type')} | "
                f"strength={memory.get('memory_strength')}"
            )
            lines.append(f"  text: {shorten(memory.get('memory_text'), 220)}")
    lines.append("")

    lines.append("[7. Potential Risks Requiring Manual Check]")
    risks = analysis["potential_risks"]

    if not risks:
        lines.append("- No potential risks were automatically flagged.")
    else:
        for risk in risks:
            lines.append("")
            lines.append(f"- risk_type: {risk.get('risk_type')}")
            lines.append(f"  message: {risk.get('message')}")
            if risk.get("memory_id"):
                lines.append(f"  memory_id: {risk.get('memory_id')}")
            if risk.get("chapter_id"):
                lines.append(f"  outline_unit: {risk.get('chapter_id')}")
            if risk.get("event_id"):
                lines.append(f"  event_id: {risk.get('event_id')}")
            if risk.get("detail_index") is not None:
                lines.append(f"  detail_index: {risk.get('detail_index')}")
            if risk.get("outline_unit_count") is not None:
                lines.append(f"  outline_unit_count: {risk.get('outline_unit_count')}")

    lines.append("")
    lines.append("[8. How to Use This Report]")
    lines.append(
        "- Use Section 2 to compare structural changes between A/B/C outline units."
    )
    lines.append(
        "- Use Section 4 to inspect continuation_detail_candidates as optional Phase3 prose-generation details."
    )
    lines.append(
        "- Use Section 5 to judge whether weak memory in C adds useful detail or introduces noise."
    )
    lines.append(
        "- Use Section 7 as a checklist for manual semantic evaluation."
    )
    lines.append(
        "- Do not interpret continuation_detail_candidates as formal foreshadowing or unresolved resolution."
    )
    lines.append(
        "- Do not interpret outline units as finalized titled chapters."
    )

    return "\n".join(lines)


# =========================
# Main
# =========================

def main():
    ensure_output_dirs()

    required_data = load_json(REQUIRED_MEMORY_PATH)
    memory_items = get_memory_list(required_data)
    memory_by_id = build_memory_index(memory_items)

    analysis = {
        "phase2_design_note": {
            "unresolved_mentions_used": False,
            "formal_foreshadowing_evaluation": False,
            "old_foreshadowing_fields_used": False,
            "formal_chapter_titles_generated": False,
            "chapters_are_outline_units": True,
            "continuation_detail_candidates_are": (
                "LLM-generated optional small details for later Phase3 prose generation, "
                "not formal foreshadowing."
            ),
        },
        "experiments": {},
        "potential_risks": [],
    }

    for exp_key in ["exp_a", "exp_b", "exp_c"]:
        exp_config = EXPERIMENTS[exp_key]

        outline_path = OUTLINE_DIR / exp_config["outline_filename"]
        eval_path = EVAL_DIR / exp_config["eval_filename"]

        outline = load_json(outline_path)
        eval_result = load_json(eval_path)

        memory_frequency = collect_memory_frequency(outline)

        top_memory_usage = []
        for memory_id, count in memory_frequency.most_common(15):
            top_memory_usage.append({
                "memory": format_memory_detail(memory_id, memory_by_id),
                "count": count,
            })

        continuation_detail_candidates = extract_continuation_detail_candidates(
            outline
        )
        weak_usage_details = collect_weak_usage_details(outline, memory_by_id)

        outline_completeness = eval_result["outline_completeness"]

        outline_unit_count = outline_completeness.get(
            "outline_unit_count",
            outline_completeness.get("chapter_count", 0)
        )

        exp_analysis = {
            "name": exp_config["name"],
            "overall_direction": outline.get("overall_direction"),
            "outline_summary": outline.get("outline_summary"),
            "chapter_overview": extract_chapter_overview(outline),
            "main_events": extract_main_events(outline),
            "continuation_detail_candidates": continuation_detail_candidates,
            "continuation_detail_type_counts": collect_detail_type_counts(
                continuation_detail_candidates
            ),
            "global_continuation_detail_notes": outline.get(
                "global_continuation_detail_notes", []
            ),
            "weak_usage_details": weak_usage_details,
            "top_memory_usage": top_memory_usage,
            "eval_summary": {
                "outline_unit_count": outline_unit_count,
                "chapter_count": outline_unit_count,  # kept for compatibility
                "main_event_count": outline_completeness["main_event_count"],
                "continuation_detail_candidate_count": outline_completeness[
                    "continuation_detail_candidate_count"
                ],
                "used_strong_memory_unique_count": eval_result[
                    "memory_utilization"
                ]["used_strong_memory_unique_count"],
                "used_weak_memory_unique_count": eval_result[
                    "memory_utilization"
                ]["used_weak_memory_unique_count"],
                "invalid_memory_ids_count": len(
                    eval_result["memory_id_traceability"]["invalid_memory_ids"]
                ),
                "experiment_rule_valid": eval_result[
                    "experiment_rule_check"
                ]["is_valid_for_experiment_setting"],
            },
        }

        analysis["experiments"][exp_key] = exp_analysis

        if exp_key == "exp_c":
            analysis["potential_risks"].extend(
                flag_potential_risks(
                    exp_key=exp_key,
                    outline=outline,
                    weak_usage_details=weak_usage_details,
                )
            )

    output_json_path = EVAL_DIR / "phase2_semantic_analysis_report.json"
    output_txt_path = EVAL_DIR / "phase2_semantic_analysis_report.txt"

    save_json(output_json_path, analysis)

    text_report = build_text_report(analysis)
    save_text(output_txt_path, text_report)

    print("=" * 70)
    print("Phase2 semantic/manual analysis support report generated.")
    print(f"Saved JSON report: {output_json_path}")
    print(f"Saved TXT report: {output_txt_path}")
    print("=" * 70)

    print("")
    print("Key points:")
    print(
        f"- Experiment C weak memory usage count: "
        f"{len(analysis['experiments']['exp_c']['weak_usage_details'])}"
    )
    print(
        f"- Potential risks flagged: "
        f"{len(analysis['potential_risks'])}"
    )


if __name__ == "__main__":
    main()