from pathlib import Path

THIS_FILE = Path(__file__).resolve()
PHASE1_DIR = THIS_FILE.parent

PHASE1_ITEM_DIR = PHASE1_DIR / "phase1_item"
PHASE1_SINGLE_DIR = PHASE1_DIR / "phase1_single_process"

PROJECT_DIR = PHASE1_DIR.parent
PHASE0_DIR = PROJECT_DIR / "phase0"

ITEMS_PATH = PHASE1_ITEM_DIR / "phase1_items.json"
INDEX_PATH = PHASE0_DIR / "faiss_index" / "phase0_faiss.index"
META_PATH = PHASE0_DIR / "faiss_index" / "phase0_faiss_meta.json"

RETRIEVE_OUTPUT_DIR = PHASE1_SINGLE_DIR / "outputs" / "retrieve"
EXTRACT_OUTPUT_DIR = PHASE1_SINGLE_DIR / "outputs" / "extract"
SELECT_OUTPUT_DIR = PHASE1_SINGLE_DIR / "outputs" / "select"

for p in [RETRIEVE_OUTPUT_DIR, EXTRACT_OUTPUT_DIR, SELECT_OUTPUT_DIR]:
    p.mkdir(parents=True, exist_ok=True)