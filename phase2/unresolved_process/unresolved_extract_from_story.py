import json
import sys
from pathlib import Path


# =========================
# Path setup
# =========================

SCRIPT_DIR = Path(__file__).resolve().parent
PHASE2_DIR = SCRIPT_DIR.parent
ROOT = PHASE2_DIR.parent

# Allow importing phase2_config.py from phase2/
sys.path.append(str(PHASE2_DIR))

from phase2_config import STORY_BIBLE_PATH
# =========================
# Output paths
# =========================

UNRESOLVED_ROOT = SCRIPT_DIR / "unresolved"

UNRESOLVED_INPUT_DIR = UNRESOLVED_ROOT / "inputs"
UNRESOLVED_LOG_DIR = UNRESOLVED_ROOT / "logs"

RAW_OUTPUT_PATH = UNRESOLVED_INPUT_DIR / "unresolved_mentions_raw.json"
LOG_OUTPUT_PATH = UNRESOLVED_LOG_DIR / "unresolved_extract_log.json"


# =========================
# Basic utilities
# =========================

def ensure_dirs():
    UNRESOLVED_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    UNRESOLVED_LOG_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def shorten(text, max_chars=300):
    if text is None:
        return ""

    text = str(text).replace("\n", " ").strip()

    if len(text) <= max_chars:
        return text

    return text[:max_chars] + "..."


# =========================
# Unresolved extraction
# =========================

def normalize_unresolved_item(item, index):

    unresolved_id = f"unresolved_{index:03d}"

    # Case 1: unresolved item is a plain string.
    if isinstance(item, str):
        return {
            "unresolved_id": unresolved_id,
            "unresolved_text": item.strip(),
            "source": "story_bible.unresolved_mentions",
            "original_format": "string",
            "original_item": item,
            "note": "Extracted from Story Bible without interpretation."
        }

    # Case 2: unresolved item is a dict.
    if isinstance(item, dict):
        unresolved_text = (
            item.get("unresolved_text")
            or item.get("mention")
            or item.get("text")
            or item.get("name")
            or item.get("summary")
            or item.get("description")
            or ""
        )

        return {
            "unresolved_id": unresolved_id,
            "unresolved_text": str(unresolved_text).strip(),
            "source": "story_bible.unresolved_mentions",
            "original_format": "dict",
            "original_item": item,
            "note": "Extracted from Story Bible without interpretation."
        }

    # Case 3: unexpected format.
    return {
        "unresolved_id": unresolved_id,
        "unresolved_text": shorten(str(item), 500),
        "source": "story_bible.unresolved_mentions",
        "original_format": type(item).__name__,
        "original_item": item,
        "note": (
            "Extracted from Story Bible without interpretation. "
            "Original format was unexpected."
        )
    }


def extract_unresolved_mentions(story_bible):

    unresolved_mentions = story_bible.get("unresolved_mentions", [])

    if unresolved_mentions is None:
        unresolved_mentions = []

    if not isinstance(unresolved_mentions, list):
        raise ValueError(
            "story_bible['unresolved_mentions'] must be a list. "
            f"Got: {type(unresolved_mentions)}"
        )

    extracted = []

    for index, item in enumerate(unresolved_mentions, start=1):
        normalized = normalize_unresolved_item(item, index)

        if not normalized.get("unresolved_text"):
            normalized["warning"] = "unresolved_text is empty after normalization."

        extracted.append(normalized)

    return extracted


# =========================
# Main
# =========================

def main():
    ensure_dirs()

    story_bible = load_json(STORY_BIBLE_PATH)
    unresolved_items = extract_unresolved_mentions(story_bible)

    output_data = {
        "source_story_bible_path": str(STORY_BIBLE_PATH),
        "count": len(unresolved_items),
        "unresolved_mentions": unresolved_items,
        
    }

    save_json(RAW_OUTPUT_PATH, output_data)

    log_data = {
        "script": "phase2_unresolved_extract.py",
        "source_story_bible_path": str(STORY_BIBLE_PATH),
        "output_path": str(RAW_OUTPUT_PATH),
        "unresolved_count": len(unresolved_items),
        "warnings": [
            item for item in unresolved_items
            if item.get("warning")
        ]
    }

    save_json(LOG_OUTPUT_PATH, log_data)

    print("=" * 70)
    print("Phase2 unresolved extraction finished.")
    print(f"Story Bible path: {STORY_BIBLE_PATH}")
    print(f"Output path: {RAW_OUTPUT_PATH}")
    print(f"Log path: {LOG_OUTPUT_PATH}")
    print(f"Unresolved count: {len(unresolved_items)}")

    if log_data["warnings"]:
        print("Warnings:")
        for item in log_data["warnings"]:
            print(f"- {item['unresolved_id']}: {item.get('warning')}")

    print("=" * 70)


if __name__ == "__main__":
    main()