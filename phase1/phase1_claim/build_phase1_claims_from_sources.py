import json
import os
import unicodedata
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List, Tuple

from openai import OpenAI


# =========================
# パス設定 / 路径设置
# =========================
CURRENT_DIR = Path(__file__).resolve().parent

INPUT_SOURCES_PATH = CURRENT_DIR / "outputs" / "claim_sources.json"
OUTPUT_CLAIMS_PATH = CURRENT_DIR / "outputs" / "claims.json"
OUTPUT_SUMMARY_PATH = CURRENT_DIR / "outputs" / "claims_summary.json"
OUTPUT_REJECTED_PATH = CURRENT_DIR / "outputs" / "rejected_claim_sources.json"
OUTPUT_DEFERRED_PATH = CURRENT_DIR / "outputs" / "deferred_claim_sources.json"


# =========================
# OpenAI クライアント / OpenAI 客户端
# =========================
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# 使用モデル / 使用模型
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


def make_claim_id(index: int) -> str:
    """claim_id を生成する / 生成 claim_id"""
    return f"claim_{index:04d}"


# =========================
# Prompt / 提示词
# =========================
SYSTEM_PROMPT = r"""
あなたは、長編物語続編生成研究のための Phase1 claim 構築を支援するアシスタントです。

あなたの仕事は、1つの claim source を後続段階に残すべきかどうかを判定することです。

この段階の基本方針：
- この段階は厳しく絞り込む段階ではありません。
- 後続の candidate filtering と item filtering でさらに絞り込みます。
- したがって、この段階では過度に保守的にならず、できるだけ残してください。
- 明らかに不適切なものだけを除外してください。
- この段階は recall 重視です。

判定方針：
- 判断に迷った場合は、deferred より accepted を優先してください。
- 判断に迷った場合は、rejected より deferred を優先してください。
- accepted にできるなら accepted を選んでください。

最重要ルール：
- accepted の場合、原則として source_text をそのまま claim_text として保持してください。
- source_text を言い換えてはいけません。
- source_text を要約してはいけません。
- source_text に新しい語を追加してはいけません。
- source_text 内の語を別の語に置き換えてはいけません。
- 文法的に自然な文へ書き換えてはいけません。
- 背景知識を補ってはいけません。
- hidden meaning を過剰に解釈してはいけません。
- unresolved の答えを推測してはいけません。

例外として許されるのは次の場合のみです：
- source_text に、後続処理の入力として問題になる「不要な記号・句読点・装飾記号」が含まれている場合
- この場合に限り、その記号だけを削除してよい
- ただし、記号以外の文字は1文字たりとも追加・削除・置換してはいけない

つまり：
- 記号削除以外の修正は禁止
- 語の追加は禁止
- 語の削除は禁止
- 語の置換は禁止
- 言い換えは禁止

source の category は以下のいずれかです：
- character
- organization
- term
- relation
- event
- unresolved
- world_constraint

カテゴリ別の基本方針：

1. character
残しやすい：
- 身分、役割、身体状態、損傷、状態変化、重要行動、戦闘行動、装備使用
除外しやすい：
- 純粋な感情、純粋な感覚描写、純粋な微小動作、修辞的描写
ただし、論理的に意味のある入力として残せるなら残してください。

2. organization
残しやすい：
- 組織行動、役割、権限、状態、所属、編制
除外しやすい：
- 純粋な見出し、ラベル、文書ヘッダ、明らかに命題性のない断片

3. term
厳密な辞書的定義だけに限定しないでください。
残しやすい：
- 定義、機能、制約、属性、存在、挙動、文脈上の用語情報
単なる用語言及で、使える情報が全くない場合のみ除外してください。

4. relation
evidence が relation label をある程度支えているなら残してください。
弱いが plausible な場合は rejected ではなく deferred を優先してください。

5. event
認識可能な出来事・発生事実なら広めに残してください。
明らかに trivial な micro-event や event 断片のみ除外してください。

6. unresolved
「未解決状態」として後続に渡す価値があるなら残してください。
答えを推測してはいけません。

7. world_constraint
規則、メカニズム、条件、安定した世界設定は残してください。
一般ルールらしく見える場合は accepted 寄りで判断してください。

claim_text の扱い：
- accepted の場合、原則として source_text をそのまま claim_text にすること
- claim_text が source_text と異なる場合、その差分は不要な記号の削除だけでなければならない
- 記号削除以外の差分がある場合、その出力は不正である
- rejected / deferred の場合は claim_text を null にすること

使用可能な claimability：
- accepted
- rejected
- deferred

使用可能な reason は以下のみです。

Accepted reasons:
- identity
- role
- state
- state_change
- body_state
- action
- combat_action
- equipment_use
- relation_supported
- event_fact
- term_definition
- term_function
- term_constraint
- world_rule
- unresolved_state

Rejected reasons:
- micro_action
- pure_description
- emotion_or_sensation
- title_or_header
- term_mention_only
- non_propositional_fragment
- context_missing
- misanchored_source
- relation_evidence_weak
- low_phase1_value
- one_off_observation
- unresolved_answer_inference

Deferred reasons:
- borderline_propositional
- needs_higher_level_merge
- context_dependent
- ambiguous_reference
- borderline_phase1_value
- possible_rule_but_unstable
- possible_definition_but_underspecified

出力は JSON のみ。
説明文は絶対に出力しないこと。
""".strip()


OUTPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "claimability": {
            "type": "string",
            "enum": ["accepted", "rejected", "deferred"]
        },
        "reason": {
            "type": "string"
        },
        "claim_text": {
            "type": ["string", "null"]
        },
        "claim_type": {
            "type": ["string", "null"]
        },
        "subject": {
            "type": ["string", "null"]
        },
        "predicate": {
            "type": ["string", "null"]
        },
        "object": {
            "type": ["string", "null"]
        }
    },
    "required": [
        "claimability",
        "reason",
        "claim_text",
        "claim_type",
        "subject",
        "predicate",
        "object"
    ]
}


# =========================
# User Prompt / 用户提示词
# =========================
def build_user_prompt(source: Dict[str, Any]) -> str:
    """1件の source 用の user prompt を作成する / 为单条 source 构建 user prompt"""
    source_json = json.dumps(source, ensure_ascii=False, indent=2)

    return f"""以下の source を判定してください。
この段階では、明らかに不適切なものだけを除外してください。
迷った場合は accepted を優先してください。

accepted の場合：
- claim_text は原則として source_text をそのまま保持してください。
- 後続処理に支障が出る不要な記号・句読点・装飾記号がある場合のみ、その記号だけ削除してよいです。
- それ以外の文字は1文字も追加・削除・置換してはいけません。

Source:
{source_json}

以下の JSON スキーマに厳密に従って、JSON のみを出力してください。"""


# =========================
# 記号検査 / 标点与符号校验
# =========================
def is_punctuation_or_symbol(ch: str) -> bool:
    """
    文字が句読点・記号類かどうか判定する
    / 判断字符是否为标点或符号
    """
    cat = unicodedata.category(ch)
    return cat.startswith("P") or cat.startswith("S")


def strip_punctuation_and_symbols(text: str) -> str:
    """
    句読点・記号類を削除した文字列を返す
    / 返回删除标点与符号后的字符串
    """
    return "".join(ch for ch in text if not is_punctuation_or_symbol(ch))


def validate_preserved_text(source_text: str, claim_text: str) -> Tuple[bool, str]:
    """
    accepted 時の claim_text がルール違反していないか検査する
    / 检查 accepted 时 claim_text 是否违规

    許可される差分：
    - 句読点・記号類の削除のみ
    不許可：
    - 文字追加
    - 非記号文字の削除
    - 語の置換
    """
    if claim_text == source_text:
        return True, "exact_match"

    src_core = strip_punctuation_and_symbols(source_text)
    claim_core = strip_punctuation_and_symbols(claim_text)

    if src_core == claim_core:
        return True, "punctuation_removed_only"

    return False, "non_punctuation_change_detected"


# =========================
# OpenAI 呼び出し / 调用 OpenAI
# =========================
def judge_source_with_llm(source: Dict[str, Any]) -> Dict[str, Any]:
    """
    LLM を使って source を判定する
    / 使用 LLM 判断 source
    """
    user_prompt = build_user_prompt(source)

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
                "name": "phase1_claim_preserve_judgement",
                "strict": True,
                "schema": OUTPUT_SCHEMA,
            }
        },
    )

    raw_text = response.output_text
    return json.loads(raw_text)


# =========================
# 判定結果補正 / 判定结果修正
# =========================
def postprocess_decision(source: Dict[str, Any], decision: Dict[str, Any]) -> Dict[str, Any]:
    """
    LLM 出力を後処理する
    / 对 LLM 输出做后处理

    accepted の場合は claim_text が
    - 原文一致
    - 記号削除のみ
    のどちらかであることを強制する
    """
    source_text = source.get("source_text", "")
    claimability = decision.get("claimability")
    claim_text = decision.get("claim_text")

    # rejected / deferred の場合は claim_text を null に統一
    # / rejected / deferred 时统一将 claim_text 设为 null
    if claimability in {"rejected", "deferred"}:
        decision["claim_text"] = None
        return decision

    # accepted なのに claim_text が null なら不正
    # / accepted 但 claim_text 为空则视为不合法
    if claimability == "accepted" and claim_text is None:
        return {
            "claimability": "deferred",
            "reason": "context_dependent",
            "claim_text": None,
            "claim_type": decision.get("claim_type"),
            "subject": decision.get("subject"),
            "predicate": decision.get("predicate"),
            "object": decision.get("object"),
            "validation_note": "accepted_but_claim_text_null",
        }

    ok, note = validate_preserved_text(source_text, claim_text)

    if ok:
        decision["validation_note"] = note
        return decision

    # もし記号削除以外の改変をしたら deferred に落とす
    # / 如果不是仅删除标点，就降为 deferred
    return {
        "claimability": "deferred",
        "reason": "context_dependent",
        "claim_text": None,
        "claim_type": decision.get("claim_type"),
        "subject": decision.get("subject"),
        "predicate": decision.get("predicate"),
        "object": decision.get("object"),
        "validation_note": "non_punctuation_change_detected",
    }


# =========================
# claim レコード構築 / 构建记录
# =========================
def build_record(
    source: Dict[str, Any],
    decision: Dict[str, Any],
    claim_id: str | None = None,
) -> Dict[str, Any]:
    """
    source と判定結果からレコードを作る
    / 根据 source 与判定结果构建记录
    """
    record = {
        "source_id": source.get("source_id"),
        "category": source.get("category"),
        "claimability": decision.get("claimability"),
        "reason": decision.get("reason"),
        "claim_text": decision.get("claim_text"),
        "claim_type": decision.get("claim_type"),
        "subject": decision.get("subject"),
        "predicate": decision.get("predicate"),
        "object": decision.get("object"),
        "source_text": source.get("source_text"),
        "raw_path": source.get("raw_path"),
        "chapter": source.get("chapter"),
        "title": source.get("title"),
        "chunk_id": source.get("chunk_id"),
        "metadata": source.get("metadata", {}),
    }

    # accepted のみ claim_id を付与する
    # / 仅对 accepted 添加 claim_id
    if claim_id is not None:
        record["claim_id"] = claim_id

    if "validation_note" in decision:
        record["validation_note"] = decision["validation_note"]

    return record


# =========================
# summary 作成 / 生成汇总
# =========================
def build_summary(
    accepted_claims: List[Dict[str, Any]],
    rejected_sources: List[Dict[str, Any]],
    deferred_sources: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """集計情報を作る / 生成统计信息"""
    accepted_by_category = Counter()
    accepted_by_reason = Counter()
    rejected_by_category = Counter()
    rejected_by_reason = Counter()
    deferred_by_category = Counter()
    deferred_by_reason = Counter()

    for item in accepted_claims:
        accepted_by_category[item["category"]] += 1
        accepted_by_reason[item["reason"]] += 1

    for item in rejected_sources:
        rejected_by_category[item["category"]] += 1
        rejected_by_reason[item["reason"]] += 1

    for item in deferred_sources:
        deferred_by_category[item["category"]] += 1
        deferred_by_reason[item["reason"]] += 1

    return {
        "accepted_total": len(accepted_claims),
        "rejected_total": len(rejected_sources),
        "deferred_total": len(deferred_sources),
        "accepted_by_category": dict(accepted_by_category),
        "accepted_by_reason": dict(accepted_by_reason),
        "rejected_by_category": dict(rejected_by_category),
        "rejected_by_reason": dict(rejected_by_reason),
        "deferred_by_category": dict(deferred_by_category),
        "deferred_by_reason": dict(deferred_by_reason),
    }


# =========================
# メイン処理 / 主处理
# =========================
def main() -> None:
    """claim_sources から claim-level entries を構築する / 从 claim_sources 构建 claim-level entries"""
    sources = load_json(INPUT_SOURCES_PATH)

    accepted_claims: List[Dict[str, Any]] = []
    rejected_sources: List[Dict[str, Any]] = []
    deferred_sources: List[Dict[str, Any]] = []

    claim_index = 1

    for idx, source in enumerate(sources, start=1):
        try:
            raw_decision = judge_source_with_llm(source)
            decision = postprocess_decision(source, raw_decision)

            if decision["claimability"] == "accepted":
                record = build_record(source, decision, make_claim_id(claim_index))
                accepted_claims.append(record)
                claim_index += 1
            elif decision["claimability"] == "rejected":
                record = build_record(source, decision, None)
                rejected_sources.append(record)
            else:
                record = build_record(source, decision, None)
                deferred_sources.append(record)

            print(
                f"[{idx}/{len(sources)}] "
                f"{source.get('source_id')} -> {decision['claimability']} "
                f"({decision.get('reason')})"
            )

        except Exception as e:
            # エラー時は deferred に落とす / 出错时降为 deferred
            fallback_decision = {
                "claimability": "deferred",
                "reason": "context_dependent",
                "claim_text": None,
                "claim_type": None,
                "subject": None,
                "predicate": None,
                "object": None,
                "validation_note": f"exception:{type(e).__name__}",
            }
            record = build_record(source, fallback_decision, None)
            deferred_sources.append(record)
            print(f"[{idx}/{len(sources)}] {source.get('source_id')} -> ERROR: {e}")

    summary = build_summary(accepted_claims, rejected_sources, deferred_sources)

    dump_json(OUTPUT_CLAIMS_PATH, accepted_claims)
    dump_json(OUTPUT_REJECTED_PATH, rejected_sources)
    dump_json(OUTPUT_DEFERRED_PATH, deferred_sources)
    dump_json(OUTPUT_SUMMARY_PATH, summary)

    print("Done.")
    print(f"accepted = {len(accepted_claims)}")
    print(f"rejected = {len(rejected_sources)}")
    print(f"deferred = {len(deferred_sources)}")


if __name__ == "__main__":
    main()