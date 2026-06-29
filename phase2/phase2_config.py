from pathlib import Path


# =========================
# Project root
# =========================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHASE2_ROOT = PROJECT_ROOT / "phase2"


# =========================
# Input files
# =========================

STORY_BIBLE_PATH = PROJECT_ROOT / "phase0" / "story_bible_phase0_A_ver.json"

REQUIRED_MEMORY_PATH = (
    PROJECT_ROOT
    / "phase1"
    / "phase1_kg_rag"
    / "phase2_inputs_kg_rag"
    / "phase1_kg_rag_outline_memory_required.json"
)

NON_REQUIRED_MEMORY_PATH = (
    PROJECT_ROOT
    / "phase1"
    / "phase1_kg_rag"
    / "phase2_inputs_kg_rag"
    / "phase1_kg_rag_outline_memory_non_required.json"
)


# =========================
# Output directories
# =========================

OUTPUT_DIR = PHASE2_ROOT / "outputs"
PROMPT_DIR = OUTPUT_DIR / "prompts"
OUTLINE_DIR = OUTPUT_DIR / "outlines"
EVAL_DIR = OUTPUT_DIR / "evaluation"
LOG_DIR = OUTPUT_DIR / "logs"


def ensure_output_dirs():
    """
    Create Phase2 output directories if they do not exist.
    """
    for path in [OUTPUT_DIR, PROMPT_DIR, OUTLINE_DIR, EVAL_DIR, LOG_DIR]:
        path.mkdir(parents=True, exist_ok=True)


# =========================
# LLM settings
# =========================

LLM_MODEL = "gpt-5.4"
TEMPERATURE = 0.3


# =========================
# Experiment settings
# =========================

EXPERIMENTS = {
    "exp_a": {
        "name": "story_bible_only",
        "description": "Experiment A: Story Bible only baseline.",
        "use_story_bible": True,
        "use_strong_memory": False,
        "use_weak_memory": False,
        "prompt_filename": "phase2_exp_a_story_bible_only_prompt.txt",
        "raw_output_filename": "phase2_exp_a_story_bible_only_raw_output.txt",
        "outline_filename": "phase2_exp_a_story_bible_only_outline.json",
        "eval_filename": "phase2_exp_a_story_bible_only_eval.json",
    },
    "exp_b": {
        "name": "story_bible_strong",
        "description": "Experiment B: Story Bible + KG-RAG strong memory.",
        "use_story_bible": True,
        "use_strong_memory": True,
        "use_weak_memory": False,
        "prompt_filename": "phase2_exp_b_story_bible_strong_prompt.txt",
        "raw_output_filename": "phase2_exp_b_story_bible_strong_raw_output.txt",
        "outline_filename": "phase2_exp_b_story_bible_strong_outline.json",
        "eval_filename": "phase2_exp_b_story_bible_strong_eval.json",
    },
    "exp_c": {
        "name": "story_bible_strong_weak",
        "description": "Experiment C: Story Bible + KG-RAG strong memory + KG-RAG weak memory.",
        "use_story_bible": True,
        "use_strong_memory": True,
        "use_weak_memory": True,
        "prompt_filename": "phase2_exp_c_story_bible_strong_weak_prompt.txt",
        "raw_output_filename": "phase2_exp_c_story_bible_strong_weak_raw_output.txt",
        "outline_filename": "phase2_exp_c_story_bible_strong_weak_outline.json",
        "eval_filename": "phase2_exp_c_story_bible_strong_weak_eval.json",
    },
}


# =========================
# Manual note
# =========================

MANUAL_UNRESOLVED_WEAK_MEMORY_ID = "kg_rag_outline_mem_0187"

PHASE2_INPUT_NOTE = (
    "Phase2 uses 205 automatically generated usable memory items: "
    "147 strong memory items and 58 weak memory items. "
    "Unresolved-derived memory is not used in Phase2. "
    "Story Bible unresolved_mentions are excluded from this experiment and will be handled in a separate future branch. "
    "This no-title Phase2 design generates structured story outline units, not finalized chapter titles."
)