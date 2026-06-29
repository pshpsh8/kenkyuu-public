import json
import os
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List

from openai import OpenAI


# =========================
# パス設定 / 路径设置
# =========================
CURRENT_DIR = Path(__file__).resolve().parent

INPUT_CANDIDATES_PATH = CURRENT_DIR.parent / "phase1_item" / "outputs" / "claim_candidates.json"

OUTPUT_DIR = CURRENT_DIR / "outputs_items"
OUTPUT_ITEMS_PATH = OUTPUT_DIR / "phase1_items.json"
OUTPUT_SUMMARY_PATH = OUTPUT_DIR / "phase1_items_summary.json"
OUTPUT_DEFERRED_PATH = OUTPUT_DIR / "deferred_candidates_for_item.json"
OUTPUT_REJECTED_PATH = OUTPUT_DIR / "rejected_candidates_for_item.json"


# =========================
# OpenAI クライアント / OpenAI 客户端
# =========================
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
MODEL_NAME = "gpt-5.4"


# =========================
# 基本関数 / 基础函数
# =========================
def load_json(path: Path) -> Any:
    """JSONファイルを読み込む / 读取 JSON 文件"""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj: Any) -> None:
    """JSONファイルを書き出す / 输出 JSON 文件"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def make_item_id(index: int) -> str:
    """item_id を生成する / 生成 item_id"""
    return f"item_{index:04d}"


def map_item_type_from_category(category: str) -> str:
    """
    category から item_type を規則的に決定する
    / 根据 category 规则映射 item_type
    """
    allowed = {
        "character",
        "organization",
        "term",
        "relation",
        "event",
        "unresolved",
        "world_constraint",
    }
    if category not in allowed:
        raise ValueError(f"Unknown category: {category}")
    return category


# =========================
# Prompt / 提示词
# =========================
SYSTEM_PROMPT = r"""
あなたは、長編物語続編生成研究のための Phase1 item structuring を支援するアシスタントです。

あなたの仕事は、accepted candidate を Phase1 evidence verification pipeline に投入可能な標準検証単位（item）として構造化することです。

重要：
- この段階は主に structuring の段階であり、強い selection の段階ではありません
- candidate 段階を通過したものは、原則として item として受け入れてください
- item 段階では、なるべく rejected を増やさないでください
- item 段階では、必要なら deferred を使ってよいですが、過度に defer しないでください
- できるだけ accepted にして、標準検証単位として整理してください

最重要ルール：
- claim_text は絶対に書き換えてはいけません
- source_text も変更してはいけません
- この段階では rewrite は一切行いません
- item_type は既に category により規則的に決まっているため、あなたは item_type を変更してはいけません
- あなたの役割は、主に subtype・verification_focus・processable・少量の itemability 判断を行うことです

itemability の意味：
- accepted:
  標準検証単位としてそのまま Phase1 に投入できる
- deferred:
  subtype や verification_focus が不安定で、追加の整理が望ましい
- rejected:
  標準検証単位として扱うには不安定すぎる（ただし極めて稀であるべき）

基本方針：
- candidate accepted の大半は item accepted にしてください
- よほど不安定でない限り rejected にしないでください
- 判断に迷う場合は rejected より deferred、deferred より accepted を優先してください

あなたが出力するのは以下のみです：
- itemability
- item_reason
- subtype
- verification_focus
- processable

allowed itemability:
- accepted
- deferred
- rejected

allowed item_reason:

Accepted:
- well_structured_verification_unit
- clear_item_type
- clear_verification_focus
- usable_for_phase1_pipeline

Deferred:
- unclear_subtype
- unclear_verification_focus
- needs_manual_structuring

Rejected:
- not_suitable_as_verification_unit
- too_unstable_for_itemization

allowed subtype by item_type:

character:
- identity
- body_state
- state_change
- action

organization:
- role
- authority
- action
- state

term:
- definition
- function
- constraint
- attribute

relation:
- ally
- adversary
- authority

event:
- action
- change
- conflict
- occurrence

unresolved:
- identity_gap
- motive_gap
- world_gap
- entity_gap

world_constraint:
- rule
- condition
- mechanism

allowed verification_focus:
- verify_identity
- verify_role
- verify_state
- verify_state_change
- verify_action
- verify_relation
- verify_term_definition
- verify_term_function
- verify_term_constraint
- verify_event_occurrence
- verify_unresolved_status
- verify_world_rule
- verify_world_condition
- verify_world_mechanism

Phase1 pipeline の概要：
- 1-1 では、item に関連する evidence を本文から検索する
- 1-2 では、検索された evidence から支持情報を抽出する
- 1-3 では、その item が supported / partially supported / unsupported のどれに近いかを判断する

processable の意味：
- true: 1-1 で evidence を検索しやすく、1-2 で支持情報を抽出しやすく、1-3 で支持判断を行いやすい標準検証単位である
- false: item としては残すが、evidence の検索・抽出・判断のいずれかが不安定で、追加整理が望ましい

item_type ごとの判断方針：

1. character
- 人物の身分、身体状態、変化、重要行動は積極的に accepted
- subtype は identity / body_state / state_change / action から選ぶ
- verification_focus は verify_identity / verify_state / verify_state_change / verify_action を使う

2. organization
- 組織の役割、権限、行動、状態を item 化する
- subtype は role / authority / action / state
- verification_focus は verify_role または verify_action を基本とする

3. term
- 用語の定義、機能、制約、属性を item 化する
- subtype は definition / function / constraint / attribute
- verification_focus は verify_term_definition / verify_term_function / verify_term_constraint を使う
- attribute に近いものは、最も近い verification_focus を選ぶ

4. relation
- 人物・勢力間の関係を item 化する
- subtype は ally / adversary / authority
- verification_focus は verify_relation

5. event
- 出来事の発生、変化、衝突を item 化する
- subtype は action / change / conflict / occurrence
- verification_focus は verify_event_occurrence

6. unresolved
- 未解決状態そのものを item 化する
- subtype は identity_gap / motive_gap / world_gap / entity_gap
- verification_focus は verify_unresolved_status

7. world_constraint
- 規則、条件、メカニズムを item 化する
- subtype は rule / condition / mechanism
- verification_focus は verify_world_rule / verify_world_condition / verify_world_mechanism

出力は JSON のみ。
説明文は絶対に出力しないこと。
""".strip()


OUTPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "itemability": {
            "type": "string",
            "enum": ["accepted", "deferred", "rejected"]
        },
        "item_reason": {
            "type": "string"
        },
        "subtype": {
            "type": "string"
        },
        "verification_focus": {
            "type": "string",
            "enum": [
                "verify_identity",
                "verify_role",
                "verify_state",
                "verify_state_change",
                "verify_action",
                "verify_relation",
                "verify_term_definition",
                "verify_term_function",
                "verify_term_constraint",
                "verify_event_occurrence",
                "verify_unresolved_status",
                "verify_world_rule",
                "verify_world_condition",
                "verify_world_mechanism",
            ]
        },
        "processable": {
            "type": "boolean"
        }
    },
    "required": [
        "itemability",
        "item_reason",
        "subtype",
        "verification_focus",
        "processable"
    ]
}


# =========================
# User Prompt / 用户提示词
# =========================
def build_user_prompt(candidate: Dict[str, Any]) -> str:
    """1件の candidate 用の user prompt を作成する / 为单条 candidate 构建 user prompt"""
    candidate_json = json.dumps(candidate, ensure_ascii=False, indent=2)

    return f"""以下の accepted candidate を、Phase1 item structuring の観点から判定してください。

重要：
- claim_text は絶対に変更しないでください
- source_text も絶対に変更しないでください
- rewrite は一切行わないでください
- item_type は category に基づいて既に決まっている前提です
- 主に subtype・verification_focus・processable・itemability を判定してください
- candidate accepted の大半は item accepted にしてください
- 強い淘汰は行わないでください

Input candidate:
{candidate_json}

以下の JSON スキーマに厳密に従って、JSON のみを出力してください。"""


# =========================
# OpenAI 呼び出し / 调用 OpenAI
# =========================
def judge_item_with_llm(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """LLM を用いて item structuring を行う / 使用 LLM 进行 item 结构化"""
    user_prompt = build_user_prompt(candidate)

    response = client.responses.create(
        model=MODEL_NAME,
        store=False,
        input=[
            {
                "role": "system",
                "content": [{"type": "input_text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": user_prompt}],
            },
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "phase1_item_structuring",
                "strict": True,
                "schema": OUTPUT_SCHEMA,
            }
        },
    )

    return json.loads(response.output_text)


# =========================
# subtype 妥当性チェック / subtype 合法性检查
# =========================
ALLOWED_SUBTYPES = {
    "character": {"identity", "body_state", "state_change", "action"},
    "organization": {"role", "authority", "action", "state"},
    "term": {"definition", "function", "constraint", "attribute"},
    "relation": {"ally", "adversary", "authority"},
    "event": {"action", "change", "conflict", "occurrence"},
    "unresolved": {"identity_gap", "motive_gap", "world_gap", "entity_gap"},
    "world_constraint": {"rule", "condition", "mechanism"},
}


def postprocess_item_decision(candidate: Dict[str, Any], decision: Dict[str, Any]) -> Dict[str, Any]:
    """
    item 判定の後処理
    / item 判定结果后处理

    - subtype が category に合わない場合は deferred に落とす
    - rejected / deferred なら processable は false に寄せる
    """
    category = candidate.get("category")
    subtype = decision.get("subtype")

    if category not in ALLOWED_SUBTYPES:
        return {
            "itemability": "deferred",
            "item_reason": "needs_manual_structuring",
            "subtype": "action",
            "verification_focus": "verify_action",
            "processable": False,
        }

    if subtype not in ALLOWED_SUBTYPES[category]:
        return {
            "itemability": "deferred",
            "item_reason": "unclear_subtype",
            "subtype": next(iter(ALLOWED_SUBTYPES[category])),
            "verification_focus": guess_default_verification_focus(category),
            "processable": False,
        }

    if decision["itemability"] in {"deferred", "rejected"}:
        decision["processable"] = False

    return decision


def guess_default_verification_focus(category: str) -> str:
    """
    category から仮の verification_focus を返す
    / 根据 category 返回一个默认 verification_focus
    """
    mapping = {
        "character": "verify_action",
        "organization": "verify_role",
        "term": "verify_term_definition",
        "relation": "verify_relation",
        "event": "verify_event_occurrence",
        "unresolved": "verify_unresolved_status",
        "world_constraint": "verify_world_rule",
    }
    return mapping[category]


# =========================
# item レコード構築 / 构建 item 记录
# =========================
def build_item_record(
    candidate: Dict[str, Any],
    decision: Dict[str, Any],
    item_id: str | None = None,
) -> Dict[str, Any]:
    """
    candidate と判定結果から item record を作る
    / 根据 candidate 与判定结果构建 item record
    """
    item_type = map_item_type_from_category(candidate["category"])

    record = {
        "candidate_id": candidate.get("candidate_id"),
        "claim_id": candidate.get("claim_id"),
        "source_id": candidate.get("source_id"),

        "category": candidate.get("category"),
        "item_type": item_type,

        "claim_text": candidate.get("claim_text"),
        "claim_type": candidate.get("claim_type"),
        "subject": candidate.get("subject"),
        "predicate": candidate.get("predicate"),
        "object": candidate.get("object"),

        "candidateability": candidate.get("candidateability"),
        "candidate_reason": candidate.get("candidate_reason"),

        "difficulty": candidate.get("difficulty"),
        "evidence_expectation": candidate.get("evidence_expectation"),
        "priority": candidate.get("priority"),

        "itemability": decision.get("itemability"),
        "item_reason": decision.get("item_reason"),
        "subtype": decision.get("subtype"),
        "verification_focus": decision.get("verification_focus"),
        "processable": decision.get("processable"),

        "source_text": candidate.get("source_text"),
        "raw_path": candidate.get("raw_path"),
        "chapter": candidate.get("chapter"),
        "title": candidate.get("title"),
        "chunk_id": candidate.get("chunk_id"),
        "metadata": candidate.get("metadata", {}),
    }

    if item_id is not None:
        record["item_id"] = item_id

    return record


# =========================
# summary 作成 / 生成 summary
# =========================
def build_summary(
    accepted_items: List[Dict[str, Any]],
    deferred_items: List[Dict[str, Any]],
    rejected_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """item summary を作る / 生成 item summary"""
    accepted_by_item_type = Counter()
    accepted_by_subtype = Counter()
    accepted_by_focus = Counter()
    accepted_by_reason = Counter()

    deferred_by_item_type = Counter()
    deferred_by_reason = Counter()

    rejected_by_item_type = Counter()
    rejected_by_reason = Counter()

    for item in accepted_items:
        accepted_by_item_type[item["item_type"]] += 1
        accepted_by_subtype[item["subtype"]] += 1
        accepted_by_focus[item["verification_focus"]] += 1
        accepted_by_reason[item["item_reason"]] += 1

    for item in deferred_items:
        deferred_by_item_type[item["item_type"]] += 1
        deferred_by_reason[item["item_reason"]] += 1

    for item in rejected_items:
        rejected_by_item_type[item["item_type"]] += 1
        rejected_by_reason[item["item_reason"]] += 1

    return {
        "accepted_total": len(accepted_items),
        "deferred_total": len(deferred_items),
        "rejected_total": len(rejected_items),

        "accepted_by_item_type": dict(accepted_by_item_type),
        "accepted_by_subtype": dict(accepted_by_subtype),
        "accepted_by_verification_focus": dict(accepted_by_focus),
        "accepted_by_item_reason": dict(accepted_by_reason),

        "deferred_by_item_type": dict(deferred_by_item_type),
        "deferred_by_item_reason": dict(deferred_by_reason),

        "rejected_by_item_type": dict(rejected_by_item_type),
        "rejected_by_item_reason": dict(rejected_by_reason),
    }


# =========================
# メイン処理 / 主处理
# =========================
def main() -> None:
    """claim_candidates.json から phase1_items を構築する / 从 claim_candidates.json 构建 phase1_items"""
    candidates = load_json(INPUT_CANDIDATES_PATH)

    accepted_items: List[Dict[str, Any]] = []
    deferred_items: List[Dict[str, Any]] = []
    rejected_items: List[Dict[str, Any]] = []

    item_index = 1

    for idx, candidate in enumerate(candidates, start=1):
        try:
            raw_decision = judge_item_with_llm(candidate)
            decision = postprocess_item_decision(candidate, raw_decision)

            if decision["itemability"] == "accepted":
                record = build_item_record(candidate, decision, make_item_id(item_index))
                accepted_items.append(record)
                item_index += 1
            elif decision["itemability"] == "deferred":
                record = build_item_record(candidate, decision, None)
                deferred_items.append(record)
            else:
                record = build_item_record(candidate, decision, None)
                rejected_items.append(record)

            print(
                f"[{idx}/{len(candidates)}] "
                f"{candidate.get('candidate_id')} -> {decision['itemability']} "
                f"({decision.get('subtype')}, {decision.get('verification_focus')})"
            )

        except Exception as e:
            fallback = {
                "itemability": "deferred",
                "item_reason": "needs_manual_structuring",
                "subtype": "action",
                "verification_focus": guess_default_verification_focus(candidate["category"]),
                "processable": False,
            }
            record = build_item_record(candidate, fallback, None)
            deferred_items.append(record)
            print(f"[{idx}/{len(candidates)}] {candidate.get('candidate_id')} -> ERROR: {e}")

    summary = build_summary(accepted_items, deferred_items, rejected_items)

    dump_json(OUTPUT_ITEMS_PATH, accepted_items)
    dump_json(OUTPUT_DEFERRED_PATH, deferred_items)
    dump_json(OUTPUT_REJECTED_PATH, rejected_items)
    dump_json(OUTPUT_SUMMARY_PATH, summary)

    print("Done.")
    print(f"accepted = {len(accepted_items)}")
    print(f"deferred = {len(deferred_items)}")
    print(f"rejected = {len(rejected_items)}")


if __name__ == "__main__":
    main()