import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openai import OpenAI


# =========================
# パス設定 / 路径设置
# =========================
BASE_DIR = Path(__file__).resolve().parent
EXTRACT_OUTPUT_DIR = BASE_DIR / "outputs_extract"
SELECT_OUTPUT_DIR = BASE_DIR / "outputs_select"
SELECT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = SELECT_OUTPUT_DIR / "phase1_select_manifest.json"


# =========================
# モデル設定 / 模型设置
# =========================
MODEL_NAME = "gpt-5.4"
MAX_SUPPORT_CANDIDATES = 6

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")


# =========================
# I/O
# =========================
def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================
# OpenAI client
# =========================
def build_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY が設定されていません。")

    if OPENAI_BASE_URL:
        return OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

    return OpenAI(api_key=OPENAI_API_KEY)


# =========================
# helper
# =========================
def item_id_from_extract_file(path: Path) -> str:
    prefix = "phase1_extract_"
    suffix = ".json"
    name = path.name
    if not name.startswith(prefix) or not name.endswith(suffix):
        raise ValueError(f"extract ファイル名の形式が不正です: {name}")
    return name[len(prefix):-len(suffix)]


def support_sort_key(x: Dict[str, Any]) -> Tuple:
    return (
        1 if x.get("direct_support", False) else 0,
        x.get("unit_score", 0),
        x.get("best_support_score", 0),
        -x.get("result_rank", 999),
    )


# =========================
# support unit 収集 / 收集 support units
# =========================
def collect_support_candidates(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    seen = set()

    for i, result in enumerate(results, start=1):
        if not isinstance(result, dict):
            continue

        paragraph = (result.get("text") or "").strip()
        best_support_score = result.get("best_support_score", 0)

        support_units = result.get("support_units", [])
        if not isinstance(support_units, list):
            continue

        for unit in support_units:
            if not isinstance(unit, dict):
                continue

            text = (unit.get("text") or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)

            candidates.append({
                "candidate_id": f"cand_{len(candidates) + 1}",
                "text": text,
                "source_paragraph": paragraph,
                "result_rank": i,
                "unit_score": unit.get("unit_score", 0),
                "best_support_score": best_support_score,
                "direct_support": bool(unit.get("direct_support", False)),
                "support_labels": unit.get("support_labels", []),
                "focus_match_words": unit.get("focus_match_words", []),
            })

    candidates.sort(key=support_sort_key, reverse=True)
    return candidates[:MAX_SUPPORT_CANDIDATES]


# =========================
# prompt
# =========================
def build_system_prompt() -> str:
    return (
        "あなたは小説分析における最終証拠判定アシスタントです。"
        "与えられた Story Bible 由来の item claim と、原文から抽出済みの support candidates を見て、"
        "最終的にその claim が supported / partially_supported / unsupported のどれに当たるかを判定してください。"
        "キーワード一致だけで supported にしないでください。"
        "claim の核心がどこまで直接支えられているかを重視してください。"
        "event では出来事の核心動作や発生そのものが書かれているかを重視してください。"
        "relation では単なる共起ではなく、関係性そのものが示されているかを重視してください。"
        "world_constraint では世界の規則・条件・仕組みそのものが示されているかを重視してください。"
        "unresolved では未解決性・不明性・探索対象が実際に示されているかを重視してください。"
        "出力は必ず JSON のみで返してください。"
    )


def build_user_prompt(
    item_id: str,
    item_type: str,
    subtype: str,
    verification_focus: str,
    claim_text: str,
    subject: str,
    predicate: str,
    obj: str,
    candidates: List[Dict[str, Any]],
) -> str:
    return f"""
以下は Story Bible 由来の item claim と、Phase1-2 で抽出済みの support candidates です。
これらを基に最終判定を行ってください。

【item_id】
{item_id}

【item_type】
{item_type}

【subtype】
{subtype}

【verification_focus】
{verification_focus}

【claim_text】
{claim_text}

【subject】
{subject}

【predicate】
{predicate}

【object】
{obj}

【support candidates】
{json.dumps(candidates, ensure_ascii=False, indent=2)}

【判定ラベル】
- supported
- partially_supported
- unsupported

【判定基準】
- supported:
  claim の核心を直接支える証拠がある、または複数の強い証拠により十分に支持される
- partially_supported:
  関連証拠はあるが、claim の一部に推論が必要、または支持がやや間接的
- unsupported:
  claim の核心を支える証拠が足りない

【出力 JSON 形式】
{{
  "selection_summary": "support candidates 全体を1〜3文で要約",
  "selected_evidence": [
    {{
      "candidate_id": "cand_x",
      "text": "採用した証拠文",
      "reason": "採用理由"
    }}
  ],
  "final_judgement": "supported or partially_supported or unsupported",
  "claim_confidence": 1,
  "final_reasoning": "2〜4文程度で簡潔に述べる"
}}

注意:
- selected_evidence は 1〜4 件程度で十分
- 無理に増やさないこと
- claim_text の核心に本当に近いものだけを selected_evidence に含めること
- JSON 以外は出力しないこと
""".strip()


# =========================
# LLM 呼び出し
# =========================
def call_llm_judgement(
    client: OpenAI,
    item_id: str,
    item_type: str,
    subtype: str,
    verification_focus: str,
    claim_text: str,
    subject: str,
    predicate: str,
    obj: str,
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": build_system_prompt()},
            {
                "role": "user",
                "content": build_user_prompt(
                    item_id=item_id,
                    item_type=item_type,
                    subtype=subtype,
                    verification_focus=verification_focus,
                    claim_text=claim_text,
                    subject=subject,
                    predicate=predicate,
                    obj=obj,
                    candidates=candidates,
                ),
            },
        ],
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("LLM 出力が空です。")

    return json.loads(content)


# =========================
# normalize
# =========================
def normalize_llm_output(
    llm_output: Dict[str, Any],
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    cand_map = {c["candidate_id"]: c for c in candidates}

    selection_summary = llm_output.get("selection_summary", "")
    selected_evidence = llm_output.get("selected_evidence", [])
    final_judgement = llm_output.get("final_judgement", "unsupported")
    claim_confidence = llm_output.get("claim_confidence", 1)
    final_reasoning = llm_output.get("final_reasoning", "")

    if final_judgement not in {"supported", "partially_supported", "unsupported"}:
        final_judgement = "unsupported"

    try:
        claim_confidence = int(claim_confidence)
    except Exception:
        claim_confidence = 1
    claim_confidence = max(1, min(5, claim_confidence))

    normalized_selected: List[Dict[str, Any]] = []
    seen = set()

    if not isinstance(selected_evidence, list):
        selected_evidence = []

    for ev in selected_evidence:
        if not isinstance(ev, dict):
            continue

        cid = ev.get("candidate_id")
        if cid not in cand_map or cid in seen:
            continue
        seen.add(cid)

        base = cand_map[cid]
        normalized_selected.append({
            "candidate_id": cid,
            "text": base["text"],
            "reason": ev.get("reason", ""),
            "unit_score": base.get("unit_score", 0),
            "best_support_score": base.get("best_support_score", 0),
            "direct_support": base.get("direct_support", False),
            "support_labels": base.get("support_labels", []),
            "focus_match_words": base.get("focus_match_words", []),
            "result_rank": base.get("result_rank", 999),
            "source_paragraph": base.get("source_paragraph", ""),
        })

    normalized_selected = normalized_selected[:4]

    return {
        "selection_summary": selection_summary,
        "selected_evidence": normalized_selected,
        "final_judgement": final_judgement,
        "claim_confidence": claim_confidence,
        "final_reasoning": final_reasoning,
    }


# =========================
# 1件処理
# =========================
def process_one_file(input_path: Path, client: OpenAI) -> Tuple[str, str, int, int, str]:
    data = load_json(input_path)
    if not isinstance(data, dict):
        raise ValueError("入力JSONのトップレベルが dict ではありません。")

    item_id = data.get("item_id") or item_id_from_extract_file(input_path)
    item_type = data.get("item_type", "")
    subtype = data.get("subtype", "")
    verification_focus = data.get("verification_focus", "")
    claim_text = data.get("claim_text", "")
    subject = data.get("subject", "")
    predicate = data.get("predicate", "")
    obj = data.get("object", "")
    results = data.get("results", [])

    if not isinstance(results, list):
        results = []

    candidates = collect_support_candidates(results)

    output_path = SELECT_OUTPUT_DIR / f"phase1_select_{item_id}.json"

    if not candidates:
        out = {
            "phase": "phase1-3",
            "source_stage": "phase1-2-item-based",
            "item_id": item_id,
            "item_type": item_type,
            "subtype": subtype,
            "verification_focus": verification_focus,
            "claim_text": claim_text,
            "subject": subject,
            "predicate": predicate,
            "object": obj,
            "model": MODEL_NAME,
            "num_support_candidates": 0,
            "candidate_support_units": [],
            "selection_summary": "",
            "selected_evidence": [],
            "final_judgement": "unsupported",
            "claim_confidence": 1,
            "final_reasoning": "support candidates が収集できなかったため、unsupported とした。",
            "status": "empty",
        }
        save_json(output_path, out)
        return item_id, "empty", 0, 0, "unsupported"

    llm_output = call_llm_judgement(
        client=client,
        item_id=item_id,
        item_type=item_type,
        subtype=subtype,
        verification_focus=verification_focus,
        claim_text=claim_text,
        subject=subject,
        predicate=predicate,
        obj=obj,
        candidates=candidates,
    )

    normalized = normalize_llm_output(llm_output, candidates)

    out = {
        "phase": "phase1-3",
        "source_stage": "phase1-2-item-based",
        "item_id": item_id,
        "item_type": item_type,
        "subtype": subtype,
        "verification_focus": verification_focus,
        "claim_text": claim_text,
        "subject": subject,
        "predicate": predicate,
        "object": obj,
        "model": MODEL_NAME,
        "num_support_candidates": len(candidates),
        "candidate_support_units": candidates,
        "selection_summary": normalized["selection_summary"],
        "selected_evidence": normalized["selected_evidence"],
        "final_judgement": normalized["final_judgement"],
        "claim_confidence": normalized["claim_confidence"],
        "final_reasoning": normalized["final_reasoning"],
        "status": "success",
    }

    save_json(output_path, out)

    return (
        item_id,
        "success",
        len(candidates),
        len(out["selected_evidence"]),
        out["final_judgement"],
    )


# =========================
# Main
# =========================
def main() -> None:
    input_files = sorted(EXTRACT_OUTPUT_DIR.glob("phase1_extract_*.json"))

    if not input_files:
        print(f"[INFO] extract json がありません: {EXTRACT_OUTPUT_DIR}")
        return

    client = build_client()

    ok_count = 0
    fail_count = 0
    judge_counter = {
        "supported": 0,
        "partially_supported": 0,
        "unsupported": 0,
    }
    manifest = []

    print("[START] batch judgement item-based")
    print(f"input_dir : {EXTRACT_OUTPUT_DIR}")
    print(f"output_dir: {SELECT_OUTPUT_DIR}")
    print(f"num_files : {len(input_files)}")

    for input_path in input_files:
        try:
            item_id, status, num_candidates, num_final, final_judgement = process_one_file(input_path, client)
            print(
                f"[OK] {input_path.name} -> phase1_select_{item_id}.json "
                f"({status}, cands={num_candidates}, final={num_final}, judgement={final_judgement})"
            )
            ok_count += 1
            if final_judgement in judge_counter:
                judge_counter[final_judgement] += 1

            manifest.append({
                "item_id": item_id,
                "status": status,
                "num_support_candidates": num_candidates,
                "num_selected_evidence": num_final,
                "final_judgement": final_judgement,
                "source_file": input_path.name,
            })

        except Exception as e:
            print(f"[FAIL] {input_path.name}: {e}")
            fail_count += 1
            manifest.append({
                "item_id": input_path.name,
                "status": "fail",
                "error": str(e),
                "source_file": input_path.name,
            })

    save_json(MANIFEST_PATH, {
        "summary": {
            "num_files": len(input_files),
            "success": ok_count,
            "failed": fail_count,
            "judgement_counter": judge_counter,
        },
        "items": manifest,
    })

    print("[DONE] batch judgement item-based finished")
    print(f"success: {ok_count}")
    print(f"failed : {fail_count}")
    print(
        "judgement summary: "
        f"supported={judge_counter['supported']}, "
        f"partially_supported={judge_counter['partially_supported']}, "
        f"unsupported={judge_counter['unsupported']}"
    )


if __name__ == "__main__":
    main()