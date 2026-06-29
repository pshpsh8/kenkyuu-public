import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parent

EXTRACT_OUTPUT_DIR = BASE_DIR / "outputs" / "extract"
SELECT_OUTPUT_DIR = BASE_DIR / "outputs" / "select"
SELECT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = BASE_DIR / "outputs" / "phase1_kg_rag_select_manifest.json"

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5.4")
MAX_SUPPORT_CANDIDATES = 6

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def build_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY が設定されていません。")

    if OPENAI_BASE_URL:
        return OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

    return OpenAI(api_key=OPENAI_API_KEY)


def item_id_from_extract_file(path: Path) -> str:
    prefix = "phase1_kg_rag_extract_"
    suffix = ".json"
    name = path.name

    if not name.startswith(prefix) or not name.endswith(suffix):
        raise ValueError(f"KG-RAG extract ファイル名の形式が不正です: {name}")

    return name[len(prefix):-len(suffix)]


def support_sort_key(x: Dict[str, Any]) -> Tuple:
    return (
        1 if x.get("direct_support", False) else 0,
        x.get("unit_score", 0),
        x.get("best_support_score", 0),
        1 if x.get("candidate_origin") == "vector_plus_kg" else 0,
        -x.get("result_rank", 999),
    )


def collect_support_candidates(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    seen = set()

    for i, result in enumerate(results, start=1):
        if not isinstance(result, dict):
            continue

        paragraph = (result.get("text") or "").strip()
        best_support_score = result.get("best_support_score", 0)

        kg_rag_origin = result.get("kg_rag_origin", {})
        if not isinstance(kg_rag_origin, dict):
            kg_rag_origin = {}

        retrieval_sources = kg_rag_origin.get("retrieval_sources", result.get("retrieval_sources", []))
        candidate_origin = kg_rag_origin.get("candidate_origin", result.get("candidate_origin"))
        merge_priority = kg_rag_origin.get("merge_priority", result.get("merge_priority"))
        vector_rank = kg_rag_origin.get("vector_rank", result.get("vector_rank"))
        kg_rank = kg_rag_origin.get("kg_rank", result.get("kg_rank"))
        kg_score = kg_rag_origin.get("kg_score", result.get("kg_score"))
        kg_lexical_overlap = kg_rag_origin.get("kg_lexical_overlap", result.get("kg_lexical_overlap"))
        kg_match_reasons = kg_rag_origin.get("kg_match_reasons", result.get("kg_match_reasons", []))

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

                "retrieval_sources": retrieval_sources,
                "candidate_origin": candidate_origin,
                "merge_priority": merge_priority,
                "vector_rank": vector_rank,
                "kg_rank": kg_rank,
                "kg_score": kg_score,
                "kg_lexical_overlap": kg_lexical_overlap,
                "kg_match_reasons": kg_match_reasons,
            })

    candidates.sort(key=support_sort_key, reverse=True)
    return candidates[:MAX_SUPPORT_CANDIDATES]


def build_system_prompt() -> str:
    return (
        "あなたは小説分析における最終証拠判定アシスタントです。"
        "与えられた Story Bible 由来の item claim と、KG-RAG retrieval 後に抽出された support candidates を見て、"
        "最終的にその claim が supported / partially_supported / unsupported のどれに当たるかを判定してください。"
        "KG-RAG の retrieval_sources や candidate_origin は参考情報ですが、それ自体は直接証拠ではありません。"
        "vector_plus_kg は構造的にも意味的にも関連する可能性が高いことを示しますが、"
        "最終判定は必ず support candidate の本文が claim の核心を支えているかに基づいてください。"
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
    retrieval_method: str,
    candidates: List[Dict[str, Any]],
) -> str:
    return f"""
以下は Story Bible 由来の item claim と、Phase1 KG-RAG 1-2 で抽出済みの support candidates です。
これらを基に最終判定を行ってください。

【item_id】
{item_id}

【item_type】
{item_type}

【subtype】
{subtype}

【verification_focus】
{verification_focus}

【retrieval_method】
{retrieval_method}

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

【KG-RAG に関する注意】
- retrieval_sources に "kg" が含まれることは、KG 上で関連チャンクとして取得されたことを示す
- candidate_origin が "vector_plus_kg" の場合、vector retrieval と KG retrieval の両方で取得されたことを示す
- ただし、KG による関連性は直接支持を意味しない
- 最終判断では、必ず text と source_paragraph の本文内容を優先すること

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
- KG 由来であっても、本文が claim を支えていなければ採用しないこと
- JSON 以外は出力しないこと
""".strip()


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
    retrieval_method: str,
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
                    retrieval_method=retrieval_method,
                    candidates=candidates,
                ),
            },
        ],
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("LLM 出力が空です。")

    return json.loads(content)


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

            "retrieval_sources": base.get("retrieval_sources", []),
            "candidate_origin": base.get("candidate_origin"),
            "merge_priority": base.get("merge_priority"),
            "vector_rank": base.get("vector_rank"),
            "kg_rank": base.get("kg_rank"),
            "kg_score": base.get("kg_score"),
            "kg_lexical_overlap": base.get("kg_lexical_overlap"),
            "kg_match_reasons": base.get("kg_match_reasons", []),
        })

    normalized_selected = normalized_selected[:4]

    return {
        "selection_summary": selection_summary,
        "selected_evidence": normalized_selected,
        "final_judgement": final_judgement,
        "claim_confidence": claim_confidence,
        "final_reasoning": final_reasoning,
    }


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
    retrieval_method = data.get("retrieval_method", "")
    results = data.get("results", [])

    if not isinstance(results, list):
        results = []

    candidates = collect_support_candidates(results)

    output_path = SELECT_OUTPUT_DIR / f"phase1_kg_rag_select_{item_id}.json"

    if not candidates:
        out = {
            "phase": "phase1-3-kg-rag",
            "source_stage": "phase1-2-kg-rag",
            "retrieval_method": retrieval_method,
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
        retrieval_method=retrieval_method,
        candidates=candidates,
    )

    normalized = normalize_llm_output(llm_output, candidates)

    out = {
        "phase": "phase1-3-kg-rag",
        "source_stage": "phase1-2-kg-rag",
        "retrieval_method": retrieval_method,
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


def build_manifest_summary(manifest_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    judge_counter = {
        "supported": 0,
        "partially_supported": 0,
        "unsupported": 0,
    }

    success = 0
    empty = 0
    failed = 0

    for row in manifest_items:
        status = row.get("status")

        if status == "success":
            success += 1
        elif status == "empty":
            empty += 1
        elif status == "fail":
            failed += 1

        judgement = row.get("final_judgement")
        if judgement in judge_counter:
            judge_counter[judgement] += 1

    return {
        "num_files": len(manifest_items),
        "success": success,
        "empty": empty,
        "failed": failed,
        "judgement_counter": judge_counter,
    }


def main() -> None:
    input_files = sorted(EXTRACT_OUTPUT_DIR.glob("phase1_kg_rag_extract_item_*.json"))

    if not input_files:
        print(f"[INFO] KG-RAG extract json がありません: {EXTRACT_OUTPUT_DIR}")
        return

    client = build_client()
    manifest_items = []

    print("[START] batch judgement KG-RAG")
    print(f"input_dir : {EXTRACT_OUTPUT_DIR}")
    print(f"output_dir: {SELECT_OUTPUT_DIR}")
    print(f"num_files : {len(input_files)}")
    print(f"model     : {MODEL_NAME}")

    for input_path in input_files:
        try:
            item_id, status, num_candidates, num_final, final_judgement = process_one_file(input_path, client)

            print(
                f"[OK] {input_path.name} -> phase1_kg_rag_select_{item_id}.json "
                f"({status}, cands={num_candidates}, final={num_final}, judgement={final_judgement})"
            )

            manifest_items.append({
                "item_id": item_id,
                "status": status,
                "num_support_candidates": num_candidates,
                "num_selected_evidence": num_final,
                "final_judgement": final_judgement,
                "source_file": input_path.name,
                "output_file": f"phase1_kg_rag_select_{item_id}.json",
            })

        except Exception as e:
            print(f"[FAIL] {input_path.name}: {e}")

            manifest_items.append({
                "item_id": input_path.name,
                "status": "fail",
                "error": str(e),
                "source_file": input_path.name,
            })

    summary = build_manifest_summary(manifest_items)

    save_json(MANIFEST_PATH, {
        "summary": summary,
        "items": manifest_items,
    })

    print("[DONE] batch judgement KG-RAG finished")
    print(f"success: {summary['success']}")
    print(f"empty  : {summary['empty']}")
    print(f"failed : {summary['failed']}")
    print(
        "judgement summary: "
        f"supported={summary['judgement_counter']['supported']}, "
        f"partially_supported={summary['judgement_counter']['partially_supported']}, "
        f"unsupported={summary['judgement_counter']['unsupported']}"
    )


if __name__ == "__main__":
    main()