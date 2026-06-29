import json
from pathlib import Path
from collections import defaultdict, Counter


# ============================================================
# Path settings
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = BASE_DIR / "outputs_select" / "phase1_verified_items.json"

OUTPUT_DIR = BASE_DIR / "outputs_memory"

OUTPUT_MEMORY_PATH = OUTPUT_DIR / "phase1_verified_memory_set.json"
OUTPUT_SUMMARY_PATH = OUTPUT_DIR / "phase1_verified_memory_set_summary.json"

OUTPUT_CORE_PATH = OUTPUT_DIR / "phase1_core_memory_supported.json"
OUTPUT_CANDIDATE_PATH = OUTPUT_DIR / "phase1_candidate_memory_partially_supported.json"
OUTPUT_EXCLUDED_PATH = OUTPUT_DIR / "phase1_excluded_memory_unsupported.json"
OUTPUT_REVIEW_REQUIRED_PATH = OUTPUT_DIR / "phase1_review_required_memory.json"


# ============================================================
# Basic utilities
# ============================================================

def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def is_non_empty(value):
    return value not in [None, "", [], {}]


def get_first_existing(item: dict, keys: list, default=None):
    """
    Safely get the first existing non-empty value from a dict.
    """
    if not isinstance(item, dict):
        return default

    for key in keys:
        value = item.get(key)
        if is_non_empty(value):
            return value

    return default


# ============================================================
# Status normalization
# ============================================================

VALID_JUDGEMENT_STATUSES = {
    "supported",
    "partially_supported",
    "unsupported"
}

PIPELINE_SUCCESS_VALUES = {
    "success",
    "succeeded",
    "ok",
    "done",
    "completed"
}


def normalize_status(status) -> str:
    """
    Normalize judgement status.

    Important:
        "success" is NOT a judgement result.
        It only means the pipeline process succeeded.
    """

    if status is None:
        return "unknown"

    if not isinstance(status, str):
        status = str(status)

    s = status.strip().lower()

    # Pipeline status should not be treated as judgement.
    if s in PIPELINE_SUCCESS_VALUES:
        return "unknown"

    if s in ["supported", "support", "fully_supported", "full_supported"]:
        return "supported"

    if s in [
        "partially_supported",
        "partial",
        "partially supported",
        "partial_supported",
        "partly_supported",
        "partly supported"
    ]:
        return "partially_supported"

    if s in [
        "unsupported",
        "not_supported",
        "not supported",
        "no_support",
        "no support"
    ]:
        return "unsupported"

    return s


def is_valid_judgement_status(value) -> bool:
    return normalize_status(value) in VALID_JUDGEMENT_STATUSES


# ============================================================
# Deep search utilities
# ============================================================

def deep_find_value_by_keys(obj, target_keys):
    """
    Recursively search nested dict/list for the first non-empty value
    whose key is in target_keys.
    """

    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in target_keys and is_non_empty(value):
                return value

        for value in obj.values():
            found = deep_find_value_by_keys(value, target_keys)
            if is_non_empty(found):
                return found

    elif isinstance(obj, list):
        for x in obj:
            found = deep_find_value_by_keys(x, target_keys)
            if is_non_empty(found):
                return found

    return None


def deep_find_valid_status(obj):
    """
    Recursively find supported / partially_supported / unsupported.

    This function ignores pipeline status such as success.
    """

    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str):
                normalized = normalize_status(value)
                if normalized in VALID_JUDGEMENT_STATUSES:
                    return normalized

            found = deep_find_valid_status(value)
            if found in VALID_JUDGEMENT_STATUSES:
                return found

    elif isinstance(obj, list):
        for x in obj:
            found = deep_find_valid_status(x)
            if found in VALID_JUDGEMENT_STATUSES:
                return found

    elif isinstance(obj, str):
        normalized = normalize_status(obj)
        if normalized in VALID_JUDGEMENT_STATUSES:
            return normalized

    return None


# ============================================================
# Field extraction
# ============================================================

def get_item_id(item: dict, index: int):
    """
    Get item id from top-level or nested fields.
    """

    value = get_first_existing(
        item,
        [
            "item_id",
            "id",
            "claim_id",
            "source_item_id",
            "verified_item_id"
        ],
        default=None
    )

    if not value:
        value = deep_find_value_by_keys(
            item,
            [
                "item_id",
                "claim_id",
                "source_item_id",
                "verified_item_id"
            ]
        )

    if not value:
        value = f"item_{index:06d}"

    return str(value)


def get_item_type(item: dict):
    """
    Get item type.
    """

    value = get_first_existing(
        item,
        [
            "item_type",
            "type",
            "category",
            "source_type"
        ],
        default=None
    )

    if not value:
        value = deep_find_value_by_keys(
            item,
            [
                "item_type",
                "source_type",
                "category"
            ]
        )

    if not value:
        value = "unknown"

    return str(value)


def get_judgement_status(item: dict):
    """
    Get actual verification judgement.

    Very important:
        top-level status == success must be ignored.
        That is only a pipeline execution status.
    """

    # 1. First check explicit top-level judgement fields.
    value = get_first_existing(
        item,
        [
            "judgement_status",
            "verification_status",
            "final_judgement_status",
            "final_verification_status",
            "support_status",
            "evidence_status",
            "decision",
            "label"
        ],
        default=None
    )

    normalized = normalize_status(value)
    if normalized in VALID_JUDGEMENT_STATUSES:
        return normalized

    # 2. Check common nested judgement containers.
    for container_key in [
        "judgement",
        "final_judgement",
        "verification",
        "final_verification",
        "select_result",
        "selection_result",
        "result",
        "final_result",
        "summary"
    ]:
        container = item.get(container_key)
        if isinstance(container, dict):
            value = get_first_existing(
                container,
                [
                    "judgement_status",
                    "verification_status",
                    "final_status",
                    "status",
                    "support_status",
                    "evidence_status",
                    "decision",
                    "label"
                ],
                default=None
            )

            normalized = normalize_status(value)
            if normalized in VALID_JUDGEMENT_STATUSES:
                return normalized

    # 3. Search judgement-related keys recursively.
    value = deep_find_value_by_keys(
        item,
        [
            "judgement_status",
            "verification_status",
            "final_judgement_status",
            "final_verification_status",
            "final_status",
            "support_status",
            "evidence_status",
            "decision",
            "label"
        ]
    )

    normalized = normalize_status(value)
    if normalized in VALID_JUDGEMENT_STATUSES:
        return normalized

    # 4. Last fallback: search any valid status string recursively.
    found = deep_find_valid_status(item)
    if found in VALID_JUDGEMENT_STATUSES:
        return found

    return "unknown"


def value_to_text(value):
    """
    Convert value into readable text.
    """

    if value is None:
        return ""

    if isinstance(value, str):
        return value

    if isinstance(value, list):
        return " / ".join([value_to_text(x) for x in value if is_non_empty(x)])

    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)

    return str(value)


def find_claim_from_known_containers(item: dict):
    """
    Try to find claim text from likely item containers.

    This avoids accidentally using evidence text as claim.
    """

    claim_keys = [
        "memory_text",
        "claim_text",
        "claim",
        "statement",
        "item_text",
        "source_text",
        "description"
    ]

    # 1. Top-level first.
    value = get_first_existing(item, claim_keys, default=None)
    if is_non_empty(value):
        return value_to_text(value)

    # 2. Common nested item containers.
    for container_key in [
        "item",
        "source_item",
        "verified_item",
        "input_item",
        "original_item",
        "claim_item",
        "claim_source",
        "source_claim"
    ]:
        container = item.get(container_key)
        if isinstance(container, dict):
            value = get_first_existing(container, claim_keys, default=None)
            if is_non_empty(value):
                return value_to_text(value)

    # 3. Deep search only for specific claim-like keys.
    # Do not use generic "text" here, because it may pick evidence text.
    value = deep_find_value_by_keys(
        item,
        [
            "memory_text",
            "claim_text",
            "claim",
            "statement",
            "item_text",
            "source_text",
            "description"
        ]
    )

    if is_non_empty(value):
        return value_to_text(value)

    return ""


def build_memory_text(item: dict):
    """
    Decide the memory_text used by Phase2.
    """

    text = find_claim_from_known_containers(item)

    if text:
        return text

    return ""


def extract_evidence(item: dict):
    """
    Collect evidence from possible field names.

    This function is tolerant because field names may differ
    depending on previous pipeline versions.
    """

    evidence = get_first_existing(
        item,
        [
            "evidence",
            "selected_evidence",
            "final_evidence",
            "evidence_items",
            "supporting_evidence",
            "attached_evidence",
            "selected_candidates",
            "best_evidence"
        ],
        default=None
    )

    if not evidence:
        evidence = deep_find_value_by_keys(
            item,
            [
                "selected_evidence",
                "final_evidence",
                "evidence_items",
                "supporting_evidence",
                "attached_evidence",
                "selected_candidates",
                "best_evidence"
            ]
        )

    if isinstance(evidence, str):
        return [{"text": evidence}]

    if isinstance(evidence, list):
        return evidence

    if isinstance(evidence, dict):
        return [evidence]

    return []


def build_evidence_summary(evidence: list, max_chars: int = 240):
    """
    Create a short evidence summary for quick inspection.
    """

    texts = []

    for ev in evidence:
        if isinstance(ev, dict):
            text = get_first_existing(
                ev,
                [
                    "text",
                    "evidence_text",
                    "chunk_text",
                    "content",
                    "quote",
                    "source_paragraph"
                ],
                default=""
            )
            if text:
                texts.append(str(text))

        elif isinstance(ev, str):
            texts.append(ev)

    joined = " / ".join(texts).strip()

    if len(joined) > max_chars:
        joined = joined[:max_chars] + "..."

    return joined


# ============================================================
# Memory policy
# ============================================================

def decide_memory_policy(judgement_status: str, item_type: str):
    """
    Convert judgement status into memory policy.
    """

    judgement_status = normalize_status(judgement_status)

    if judgement_status == "supported":
        return {
            "memory_status": "core",
            "confidence": "high",
            "use_in_phase2": True,
            "phase2_usage": "hard_constraint"
        }

    if judgement_status == "partially_supported":
        return {
            "memory_status": "candidate",
            "confidence": "medium",
            "use_in_phase2": "conditional",
            "phase2_usage": "soft_reference"
        }

    if judgement_status == "unsupported":
        return {
            "memory_status": "excluded",
            "confidence": "low",
            "use_in_phase2": False,
            "phase2_usage": "excluded"
        }

    return {
        "memory_status": "review_required",
        "confidence": "unknown",
        "use_in_phase2": False,
        "phase2_usage": "review_required"
    }


def build_notes(judgement_status: str, item_type: str):
    """
    Add note for later inspection.
    """

    if judgement_status == "supported":
        return "Verified item. Can be used as stable Phase2 memory."

    if judgement_status == "partially_supported":
        if item_type == "relation":
            return "Partially supported relation. Use as soft relational memory with uncertainty."
        if item_type == "event":
            return "Partially supported event. Use as event hint, not as a strict factual constraint."
        if item_type == "unresolved":
            return "Partially supported unresolved item. Keep only as weak continuation hint."
        return "Partially supported item. Keep as candidate memory with uncertainty."

    if judgement_status == "unsupported":
        return "Unsupported item. Excluded from Phase2 memory; keep for error analysis."

    return "Status unclear. Manual review required."


def build_memory_item(item: dict, index: int):
    source_item_id = get_item_id(item, index)
    item_type = get_item_type(item)

    judgement_status = get_judgement_status(item)
    judgement_status = normalize_status(judgement_status)

    policy = decide_memory_policy(judgement_status, item_type)

    evidence = extract_evidence(item)
    memory_text = build_memory_text(item)
    evidence_summary = build_evidence_summary(evidence)

    memory_item = {
        "memory_id": f"mem_{index:06d}",
        "source_item_id": source_item_id,
        "item_type": item_type,

        "claim": memory_text,
        "memory_text": memory_text,

        "judgement_status": judgement_status,
        "memory_status": policy["memory_status"],
        "confidence": policy["confidence"],
        "use_in_phase2": policy["use_in_phase2"],
        "phase2_usage": policy["phase2_usage"],

        "evidence": evidence,
        "evidence_summary": evidence_summary,

        "notes": build_notes(judgement_status, item_type)
    }

    return memory_item


# ============================================================
# Filtering
# ============================================================

def is_manifest_item(item: dict):
    """
    Exclude manifest-like entries if they exist.
    """

    item_type = str(get_item_type(item)).lower()
    item_id = str(get_first_existing(item, ["item_id", "id"], default="")).lower()

    if item_type in ["manifest", "meta", "metadata"]:
        return True

    if "manifest" in item_id:
        return True

    return False


def extract_verified_items(data):
    """
    Support both list format and dict format.
    """

    if isinstance(data, list):
        verified_items = data

    elif isinstance(data, dict):
        verified_items = get_first_existing(
            data,
            [
                "verified_items",
                "items",
                "results",
                "data",
                "memory_items"
            ],
            default=[]
        )

    else:
        raise ValueError("Unsupported input JSON format.")

    if not isinstance(verified_items, list):
        raise ValueError("Could not find verified item list in input JSON.")

    # Exclude manifest if included.
    verified_items = [
        item for item in verified_items
        if isinstance(item, dict) and not is_manifest_item(item)
    ]

    return verified_items


# ============================================================
# Summary
# ============================================================

def build_summary(core_memory, candidate_memory, excluded_memory, review_required):
    all_items = core_memory + candidate_memory + excluded_memory + review_required

    status_counter = Counter()
    type_counter = Counter()
    type_status_counter = defaultdict(Counter)
    memory_status_counter = Counter()

    for item in all_items:
        item_type = item.get("item_type", "unknown")
        judgement_status = item.get("judgement_status", "unknown")
        memory_status = item.get("memory_status", "unknown")

        status_counter[judgement_status] += 1
        type_counter[item_type] += 1
        type_status_counter[item_type][judgement_status] += 1
        memory_status_counter[memory_status] += 1

    type_breakdown = {}

    for item_type, counter in type_status_counter.items():
        type_breakdown[item_type] = {
            "total": type_counter[item_type],
            "supported": counter.get("supported", 0),
            "partially_supported": counter.get("partially_supported", 0),
            "unsupported": counter.get("unsupported", 0),
            "unknown": counter.get("unknown", 0)
        }

    summary = {
        "total_items": len(all_items),
        "judgement_status_counts": dict(status_counter),
        "memory_status_counts": dict(memory_status_counter),
        "item_type_counts": dict(type_counter),
        "item_type_breakdown": type_breakdown,
        "phase2_memory_policy": {
            "supported": "core_memory / hard_constraint",
            "partially_supported": "candidate_memory / soft_reference",
            "unsupported": "excluded_memory / not used in Phase2",
            "unknown": "review_required / manual check"
        }
    }

    return summary


# ============================================================
# Main builder
# ============================================================

def build_verified_memory_set(verified_items):
    core_memory = []
    candidate_memory = []
    excluded_memory = []
    review_required = []

    for idx, item in enumerate(verified_items, start=1):
        memory_item = build_memory_item(item, idx)
        memory_status = memory_item["memory_status"]

        if memory_status == "core":
            core_memory.append(memory_item)

        elif memory_status == "candidate":
            candidate_memory.append(memory_item)

        elif memory_status == "excluded":
            excluded_memory.append(memory_item)

        else:
            review_required.append(memory_item)

    summary = build_summary(
        core_memory,
        candidate_memory,
        excluded_memory,
        review_required
    )

    memory_set = {
        "meta": {
            "name": "phase1_verified_memory_set",
            "baseline": "Phase1 final revised baseline",
            "source_file": str(INPUT_PATH),
            "description": (
                "Verified memory set converted from Phase1 item-level evidence verification results. "
                "Supported items are used as core memory, partially supported items are kept as candidate memory, "
                "and unsupported items are excluded from Phase2 memory."
            ),
            "total_items": len(verified_items),
            "core_memory_count": len(core_memory),
            "candidate_memory_count": len(candidate_memory),
            "excluded_memory_count": len(excluded_memory),
            "review_required_count": len(review_required)
        },
        "core_memory": core_memory,
        "candidate_memory": candidate_memory,
        "excluded_memory": excluded_memory,
        "review_required": review_required,
        "summary": summary
    }

    return memory_set


# ============================================================
# Debug helper
# ============================================================

def print_debug_if_needed(memory_set):
    """
    Print warning if too many items are review_required.
    """

    review_count = memory_set["meta"]["review_required_count"]
    total = memory_set["meta"]["total_items"]

    if total > 0 and review_count == total:
        print()
        print("WARNING:")
        print("All items became review_required.")
        print("This means judgement status fields were not correctly detected.")
        print("Please inspect the first item in phase1_verified_items.json.")
        print()


# ============================================================
# Main
# ============================================================

def main():
    data = load_json(INPUT_PATH)

    verified_items = extract_verified_items(data)

    memory_set = build_verified_memory_set(verified_items)
    summary = memory_set["summary"]

    # Save full memory set.
    save_json(memory_set, OUTPUT_MEMORY_PATH)

    # Save separated memory files.
    save_json(memory_set["core_memory"], OUTPUT_CORE_PATH)
    save_json(memory_set["candidate_memory"], OUTPUT_CANDIDATE_PATH)
    save_json(memory_set["excluded_memory"], OUTPUT_EXCLUDED_PATH)
    save_json(memory_set["review_required"], OUTPUT_REVIEW_REQUIRED_PATH)

    # Save summary.
    save_json(summary, OUTPUT_SUMMARY_PATH)

    print("Phase1 verified memory set has been built.")
    print(f"Input items: {len(verified_items)}")
    print(f"Core memory: {memory_set['meta']['core_memory_count']}")
    print(f"Candidate memory: {memory_set['meta']['candidate_memory_count']}")
    print(f"Excluded memory: {memory_set['meta']['excluded_memory_count']}")
    print(f"Review required: {memory_set['meta']['review_required_count']}")

    print()
    print("Saved files:")
    print(f"- Full memory set: {OUTPUT_MEMORY_PATH}")
    print(f"- Core memory: {OUTPUT_CORE_PATH}")
    print(f"- Candidate memory: {OUTPUT_CANDIDATE_PATH}")
    print(f"- Excluded memory: {OUTPUT_EXCLUDED_PATH}")
    print(f"- Review required: {OUTPUT_REVIEW_REQUIRED_PATH}")
    print(f"- Summary: {OUTPUT_SUMMARY_PATH}")

    print_debug_if_needed(memory_set)


if __name__ == "__main__":
    main()