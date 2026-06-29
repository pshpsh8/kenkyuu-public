import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


BASE_DIR = Path(__file__).resolve().parent

RETRIEVE_OUTPUT_DIR = BASE_DIR / "outputs" / "retrieve"
EXTRACT_OUTPUT_DIR = BASE_DIR / "outputs" / "extract"

MANIFEST_PATH = BASE_DIR / "outputs" / "phase1_kg_rag_extract_manifest.json"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def normalize_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def split_units(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    units: List[str] = []

    for line in lines:
        if len(line) <= 90:
            units.append(line)
        else:
            parts = re.split(r"(?<=[。！？])", line)
            for p in parts:
                p = p.strip()
                if p:
                    units.append(p)

    return units


def unique_keep_order(seq: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []

    for x in seq:
        x = (x or "").strip()
        if not x or x in seen:
            continue

        seen.add(x)
        out.append(x)

    return out


def split_simple_keywords(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    tokens = re.findall(r"[一-龯ぁ-んァ-ヴーA-Za-z0-9・＝=]{2,}", text)
    tokens = [t.strip("・＝=") for t in tokens if len(t.strip("・＝=")) >= 2]
    return unique_keep_order(tokens)


def is_metadata_like_text(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True

    bad_markers = [
        "第１章", "第2章", "第２章", "最終話へ続く", "へ続く",
        "続きです", "前回の続き", "ここまで読んでいただいて",
        "ありがとうございました", "完結", "次回", "拙い文章",
        "その結末は", "お楽しみに", "ご覧ください", "次回へ",
    ]

    return any(m in t for m in bad_markers)


def is_teaser_like_text(text: str) -> bool:
    t = (text or "").strip()

    teaser_patterns = [
        "その結末は",
        "この先",
        "次回",
        "お楽しみに",
        "へ続く",
    ]

    return any(p in t for p in teaser_patterns)


FOCUS_HINTS = {
    "verify_identity": ["正体", "身分", "誰", "人物", "修理屋"],
    "verify_role": ["役割", "任務", "権限", "所属", "部隊", "親衛"],
    "verify_state": ["状態", "損傷", "負傷", "異常", "使えない", "失う"],
    "verify_state_change": ["変化", "覚醒", "回復", "硬直", "始めた", "消え失せる"],
    "verify_action": ["行動", "戦闘", "使用", "支援", "構えた", "握り直す", "支えた"],
    "verify_relation": ["関係", "敵対", "協力", "支配", "従う", "命令", "患者", "守る", "庇う", "支える", "味方", "仲間"],
    "verify_term_definition": ["定義", "意味", "とは", "あれは", "その名は"],
    "verify_term_function": ["機能", "用途", "働き", "役割", "起動", "発動", "追跡"],
    "verify_term_constraint": ["制約", "条件", "制限", "不可", "できない"],
    "verify_event_occurrence": ["発生", "出来事", "起きる"],
    "verify_unresolved_status": ["不明", "未解明", "謎", "未解決"],
    "verify_world_rule": ["規則", "ルール", "法則"],
    "verify_world_condition": ["条件", "場合", "とき"],
    "verify_world_mechanism": ["仕組み", "埋め込まれる", "組み込まれる", "仕込まれる", "作動"],
}


def get_focus_hints(verification_focus: str) -> List[str]:
    return FOCUS_HINTS.get(verification_focus, [])


RELATION_HINT_WORDS = [
    "患者", "守る", "庇う", "支える", "味方", "仲間",
    "協力", "共闘", "従う", "命令", "支配", "敵", "敵対"
]


EVENT_PREDICATE_HINTS = {
    "現れる": [
        "現れる", "現れた", "現れて", "現れ",
        "姿を見せる", "姿を現す", "姿を現した",
        "出てくる", "出てきた", "出現",
    ],
    "明かす": [
        "明かす", "明かした", "明かして",
        "告げる", "告げた", "告げて",
        "語る", "語った", "口にする", "口にした",
    ],
    "体当たりをする": [
        "体当たり", "体当たりする", "体当たりした",
        "ぶつかる", "ぶつかった",
        "突進", "突っ込む", "突っ込んだ",
        "身を投げ出す", "身を投げ出した",
    ],
    "守る": [
        "守る", "守った", "守って",
        "庇う", "庇った",
        "身を挺する", "身を挺した",
        "前に立つ", "前に立った",
    ],
    "起動する": [
        "起動", "起動する", "起動した", "起動しよう",
    ],
    "停止する": [
        "停止", "停止する", "停止した", "止まる", "止まった",
    ],
    "再起動する": [
        "再起動", "再起動する", "再起動した",
    ],
}


def normalize_predicate(predicate: str) -> str:
    p = (predicate or "").strip()

    bad_predicates = {
        "is", "are", "was", "were", "be", "been", "being",
        "has", "have", "had",
        "do", "does", "did",
        "identity", "state", "role", "action", "relation", "function",
        "ally", "adversary", "authority",
    }

    if p.lower() in bad_predicates:
        return ""

    return p


def detect_focus_patterns(unit: str, verification_focus: str, predicate: str = "") -> List[str]:
    labels: List[str] = []

    if verification_focus == "verify_identity":
        if any(x in unit for x in ["正体", "身分", "ただの", "修理屋"]):
            labels.append("identity_pattern")
        elif ("は" in unit or "だ" in unit or "である" in unit) and ("皇帝" in unit):
            labels.append("identity_pattern")

    elif verification_focus == "verify_term_definition":
        if any(x in unit for x in ["とは", "あれは", "その名は", "だ。", "である"]):
            labels.append("definition_pattern")

    elif verification_focus == "verify_term_function":
        if any(x in unit for x in ["機能", "用途", "働き", "追跡", "起動", "発動"]):
            labels.append("function_pattern")

    elif verification_focus == "verify_term_constraint":
        if any(x in unit for x in ["制約", "条件", "制限", "不可", "できない", "不可能"]):
            labels.append("constraint_pattern")

    elif verification_focus == "verify_event_occurrence":
        pred = normalize_predicate(predicate)
        if pred in EVENT_PREDICATE_HINTS:
            if any(x in unit for x in EVENT_PREDICATE_HINTS[pred]):
                labels.append("event_pattern")

    elif verification_focus == "verify_world_mechanism":
        if any(x in unit for x in ["埋め込ま", "組み込ま", "仕込ま", "作動", "機構", "仕組み"]):
            labels.append("mechanism_pattern")

    elif verification_focus == "verify_state":
        if any(x in unit for x in ["損傷", "負傷", "失い", "使えない", "硬直", "異常", "沈黙"]):
            labels.append("state_pattern")

    elif verification_focus == "verify_relation":
        if any(x in unit for x in RELATION_HINT_WORDS):
            labels.append("relation_pattern")

    return labels


def score_unit(
    unit: str,
    subject: str,
    predicate: str,
    obj: str,
    verification_focus: str,
) -> Dict[str, Any]:
    score = 0
    labels: List[str] = []
    focus_match_words: List[str] = []

    predicate = normalize_predicate(predicate)

    if subject and subject in unit:
        score += 2
        labels.append("subject_match")

    if obj and obj in unit:
        score += 2
        labels.append("object_match")

    for kw in split_simple_keywords(predicate):
        if kw and kw in unit:
            score += 2
            labels.append("predicate_match")
            focus_match_words.append(kw)

    for hint in get_focus_hints(verification_focus):
        base = hint.replace("れる", "").replace("する", "")
        if hint in unit or (base and base in unit):
            score += 1
            labels.append("focus_hint_match")
            focus_match_words.append(hint)

    if verification_focus == "verify_event_occurrence":
        pred = normalize_predicate(predicate)
        if pred in EVENT_PREDICATE_HINTS:
            for hint in EVENT_PREDICATE_HINTS[pred]:
                if hint in unit:
                    score += 4
                    labels.append("event_predicate_match")
                    focus_match_words.append(hint)

    pattern_labels = detect_focus_patterns(unit, verification_focus, predicate)
    if pattern_labels:
        score += 2
        labels.extend(pattern_labels)

    if verification_focus == "verify_relation":
        if "subject_match" in labels and "object_match" in labels and "relation_pattern" in labels:
            score += 2
            labels.append("relation_pair_bonus")

    if verification_focus == "verify_event_occurrence":
        if "event_predicate_match" in labels and "subject_match" in labels:
            score += 2
            labels.append("event_subject_bonus")

    if len(unit) <= 6:
        score -= 1

    focus_match_words = unique_keep_order(focus_match_words)
    labels = unique_keep_order(labels)

    direct_support = False

    strong_patterns = {
        "identity_pattern",
        "definition_pattern",
        "function_pattern",
        "constraint_pattern",
        "event_pattern",
        "event_predicate_match",
        "mechanism_pattern",
        "state_pattern",
        "relation_pattern",
    }

    if verification_focus == "verify_event_occurrence":
        if "event_predicate_match" in labels and (
            "subject_match" in labels or "object_match" in labels
        ):
            direct_support = True

    if not direct_support:
        if (
            "subject_match" in labels
            and "object_match" in labels
            and ("predicate_match" in labels or any(x in labels for x in strong_patterns))
        ):
            direct_support = True
        elif any(x in labels for x in strong_patterns) and (
            "predicate_match" in labels
            or ("subject_match" in labels and "object_match" in labels)
        ):
            direct_support = True

    if direct_support:
        labels.append("direct_support")

    return {
        "unit_score": score,
        "support_labels": unique_keep_order(labels),
        "focus_match_words": focus_match_words,
        "direct_support": direct_support,
    }


def extract_support_units_from_chunk(
    chunk_text: str,
    subject: str,
    predicate: str,
    obj: str,
    verification_focus: str,
    max_units: int = 3,
) -> List[Dict[str, Any]]:
    units = split_units(chunk_text)
    if not units:
        return []

    scored_units: List[Dict[str, Any]] = []

    for unit in units:
        if is_metadata_like_text(unit) or is_teaser_like_text(unit):
            continue

        info = score_unit(
            unit=unit,
            subject=subject,
            predicate=predicate,
            obj=obj,
            verification_focus=verification_focus,
        )

        if info["unit_score"] >= 1:
            scored_units.append({
                "text": unit,
                **info,
            })

    if not scored_units:
        for unit in units:
            if is_metadata_like_text(unit) or is_teaser_like_text(unit):
                continue

            info = score_unit(
                unit=unit,
                subject=subject,
                predicate=predicate,
                obj=obj,
                verification_focus=verification_focus,
            )

            if info["unit_score"] >= 0:
                scored_units.append({
                    "text": unit,
                    **info,
                })

    scored_units.sort(
        key=lambda x: (
            x["unit_score"],
            1 if x["direct_support"] else 0,
            len(x["focus_match_words"]),
        ),
        reverse=True,
    )

    uniq = []
    seen = set()

    for x in scored_units:
        if x["text"] not in seen:
            uniq.append(x)
            seen.add(x["text"])

    return uniq[:max_units]


def build_output(data: Dict[str, Any], source_file_name: str) -> Dict[str, Any]:
    item_id = data.get("item_id")
    item_type = data.get("item_type")
    subtype = data.get("subtype")
    verification_focus = data.get("verification_focus")
    claim_text = data.get("claim_text")
    subject = (data.get("subject") or "").strip()
    predicate = normalize_predicate((data.get("predicate") or "").strip())
    obj = (data.get("object") or "").strip()

    retrieved_topk = data.get("retrieved_topk", [])
    if not isinstance(retrieved_topk, list):
        retrieved_topk = []

    new_results: List[Dict[str, Any]] = []

    for result in retrieved_topk:
        text = (result.get("text") or "").strip()

        support_units = extract_support_units_from_chunk(
            chunk_text=text,
            subject=subject,
            predicate=predicate,
            obj=obj,
            verification_focus=verification_focus,
            max_units=3,
        )

        best_support_score = max([x["unit_score"] for x in support_units], default=0)

        new_result = dict(result)
        new_result["support_units"] = support_units
        new_result["best_support_score"] = best_support_score

        new_result["kg_rag_origin"] = {
            "retrieval_sources": result.get("retrieval_sources", []),
            "candidate_origin": result.get("candidate_origin"),
            "merge_priority": result.get("merge_priority"),
            "vector_rank": result.get("vector_rank"),
            "kg_rank": result.get("kg_rank"),
            "kg_score": result.get("kg_score"),
            "kg_lexical_overlap": result.get("kg_lexical_overlap"),
            "kg_match_reasons": result.get("kg_match_reasons", []),
        }

        new_results.append(new_result)

    new_results.sort(
        key=lambda x: (
            x.get("best_support_score", 0),
            x.get("score_final", 0.0),
        ),
        reverse=True,
    )

    return {
        "phase": "phase1-2-kg-rag",
        "source_stage": "phase1-1-kg-rag-retrieve",
        "retrieval_method": data.get("retrieval_method"),
        "item_id": item_id,
        "item_type": item_type,
        "subtype": subtype,
        "verification_focus": verification_focus,
        "claim_text": claim_text,
        "subject": subject,
        "predicate": predicate,
        "object": obj,
        "source_retrieve_file": source_file_name,
        "results": new_results,
        "status": "success" if new_results else "empty",
    }


def item_id_from_retrieve_file(path: Path) -> str:
    prefix = "phase1_kg_rag_retrieve_"
    suffix = ".json"
    name = path.name

    if not name.startswith(prefix) or not name.endswith(suffix):
        raise ValueError(f"Invalid KG-RAG retrieve file name: {name}")

    return name[len(prefix):-len(suffix)]


def process_one_file(input_path: Path) -> Tuple[str, str]:
    data = load_json(input_path)

    if not isinstance(data, dict):
        raise ValueError("Top-level JSON must be dict")

    item_id = data.get("item_id") or item_id_from_retrieve_file(input_path)
    out = build_output(data, input_path.name)

    output_path = EXTRACT_OUTPUT_DIR / f"phase1_kg_rag_extract_{item_id}.json"
    save_json(output_path, out)

    return item_id, out.get("status", "unknown")


def build_manifest_summary(manifest_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(manifest_items)
    success = sum(1 for x in manifest_items if x.get("status") == "success")
    empty = sum(1 for x in manifest_items if x.get("status") == "empty")
    failed = sum(1 for x in manifest_items if x.get("status") == "fail")

    return {
        "num_files": total,
        "success": success,
        "empty": empty,
        "failed": failed,
    }


def main() -> None:
    input_files = sorted(RETRIEVE_OUTPUT_DIR.glob("phase1_kg_rag_retrieve_item_*.json"))

    if not input_files:
        print(f"[INFO] no KG-RAG retrieve files: {RETRIEVE_OUTPUT_DIR}")
        return

    manifest_items = []

    print("[START] batch extract KG-RAG")
    print(f"input_dir : {RETRIEVE_OUTPUT_DIR}")
    print(f"output_dir: {EXTRACT_OUTPUT_DIR}")
    print(f"num_files : {len(input_files)}")

    for input_path in input_files:
        try:
            item_id, status = process_one_file(input_path)
            print(f"[OK] {input_path.name} -> phase1_kg_rag_extract_{item_id}.json ({status})")

            manifest_items.append({
                "item_id": item_id,
                "status": status,
                "source_file": input_path.name,
                "output_file": f"phase1_kg_rag_extract_{item_id}.json",
            })

        except Exception as e:
            print(f"[FAIL] {input_path.name}: {e}")

            manifest_items.append({
                "item_id": input_path.name,
                "status": "fail",
                "source_file": input_path.name,
                "error": str(e),
            })

    summary = build_manifest_summary(manifest_items)

    save_json(MANIFEST_PATH, {
        "summary": summary,
        "items": manifest_items,
    })

    print("[DONE] batch extract KG-RAG finished")
    print(f"success: {summary['success']}")
    print(f"empty  : {summary['empty']}")
    print(f"failed : {summary['failed']}")


if __name__ == "__main__":
    main()