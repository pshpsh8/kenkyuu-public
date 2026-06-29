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

INPUT_CLAIMS_PATH = CURRENT_DIR.parent / "phase1_claim" / "outputs" / "claims.json"

OUTPUT_DIR = CURRENT_DIR / "outputs"
OUTPUT_CANDIDATES_PATH = OUTPUT_DIR / "claim_candidates.json"
OUTPUT_SUMMARY_PATH = OUTPUT_DIR / "claim_candidates_summary.json"
OUTPUT_REJECTED_PATH = OUTPUT_DIR / "rejected_claims_for_candidate.json"
OUTPUT_DEFERRED_PATH = OUTPUT_DIR / "deferred_claims_for_candidate.json"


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


def make_candidate_id(index: int) -> str:
    """candidate_id を生成する / 生成 candidate_id"""
    return f"cand_{index:04d}"


# =========================
# Prompt / 提示词
# =========================
SYSTEM_PROMPT = r"""
あなたは、長編物語続編生成研究のための Phase1 candidate selection を支援するアシスタントです。

あなたの仕事は、与えられた claim が Phase1 evidence verification pipeline に進む価値があるかどうかを判定することです。

この段階は claim 段階よりは厳しめですが、final selection ではありません。
つまり：
- claim 段階よりは絞り込む
- しかし item 段階の前なので、厳しすぎてはいけない
- 明らかに Phase1 価値が低いものだけを除外する
- 一定の検証価値があるなら、できるだけ candidate として残す

重要：
- この段階は中程度の強さの選別です
- 最終淘汰ではありません
- 過度に保守的に判定してはいけません

判定優先順位：
- 判断に迷った場合は、rejected より deferred を優先してください
- 判断に迷った場合は、deferred より accepted を優先してください
- ある程度の Phase1 価値があるなら accepted 寄りで判断してください

この段階の目的：
- 独立した検証価値がある claim を残す
- evidence 検索・抽出・選別の対象として妥当な claim を残す
- 逆に、あまりに弱い・細かすぎる・文脈依存が強すぎる claim は除外する
- ただし、少し弱くても後続の整合性確保に役立つなら残してよい

最重要ルール：
- claim_text は絶対に書き換えてはいけません
- claim_text は入力のまま保持してください
- source_text も変更してはいけません
- この段階では rewrite は一切行いません
- candidateability と candidate 属性だけを判定してください

判定観点：
1. verification value
   - この claim は独立して検証する価値があるか
2. retrievability
   - evidence を検索・抽出できる見込みがあるか
3. granularity
   - 細かすぎず、独立した検証単位として扱えるか
4. phase1 usefulness
   - Phase1 の目的（内容整合性確保のための検証）に役立つか

カテゴリ別の基本方針：

1. character
accepted にしやすい：
- 身分、役割、身体状態、損傷、状態変化、重要行動
- 戦闘様式、支援行動、行動パターン、装備使用を示す行動
- たとえ単発の行動でも、役割理解・能力理解・人物理解に役立つなら candidate として残してよい

rejected にしやすい：
- 純粋な微小動作で、人物の継続的理解にほとんど寄与しないもの
- ただの姿勢変化だけで、Phase1 の検証価値が極めて低いもの
- 低価値な短い発話動作のみ

重要：
- character の行動を安易に too_micro と判定しないこと
- 役割、戦闘、支援、判断、能力の理解に役立つ行動は accepted 寄りで判断すること

2. organization
accepted にしやすい：
- 組織行動、役割、権限、所属、状態
- 世界観上の制度・支配構造・組織機能の理解に役立つもの

rejected にしやすい：
- 背景的すぎる言及
- ラベル的で検証価値が低いもの

3. term
accepted にしやすい：
- 定義、機能、制約、属性、存在、挙動
- 厳密な辞書的定義でなくても、世界観上の術語理解に役立つもの
- 弱い定義、弱い属性記述、弱い挙動記述でも、術語情報として使えるなら残してよい

rejected にしやすい：
- 用語が出てくるだけで、独立した術語情報として極めて弱いもの

重要：
- term を厳しすぎる基準で落とさないこと
- 世界観・設定理解に役立つなら accepted 寄りで判断すること

4. relation
accepted にしやすい：
- 継続的な関係性の理解に役立つもの
- 明示的でなくても、人物関係の理解や続編整合性に役立つなら残してよい
- 一回の相互作用であっても、人物関係の把握に有益なら accepted 寄りでよい

rejected にしやすい：
- 関係性として使うには弱すぎる、一時的すぎる、独立性が低すぎるもの

重要：
- relation に過度に強い明示性を要求しないこと
- 人物関係の整合性維持に役立つなら accepted 寄りで判断すること

5. event
accepted にしやすい：
- 物語上の節目、変化、衝突、状態変化を伴うイベント
- 小規模でも、因果・進行・結果の理解に寄与するイベント
- 多少細かくても、後続の整合性確認に役立つなら残してよい

rejected にしやすい：
- 小さすぎる動作イベントで、独立した検証価値がほぼないもの

6. unresolved
accepted にしやすい：
- 後続生成で回収価値がある未解決点
- 多少曖昧でも、伏線・謎・正体不明要素として維持価値があるもの

rejected にしやすい：
- あまりに曖昧で、後続利用価値が極めて低いもの

7. world_constraint
accepted にしやすい：
- ルール、制約、メカニズム、安定した世界設定
- 厳密な一般法則でなくても、世界の振る舞いを制約する情報

rejected にしやすい：
- 一回的現象で、一般化も再利用も難しいもの

candidateability の意味：
- accepted:
  Phase1 に進める価値がある
- rejected:
  Phase1 に進める価値が低い
- deferred:
  一定の価値はありそうだが、独立性・検索性・粒度などの面で判断保留

allowed candidateability:
- accepted
- rejected
- deferred

allowed candidate_reason:

Accepted:
- high_verification_value
- stable_entity_fact
- stable_relation_fact
- stable_term_info
- stable_world_rule
- important_event
- important_unresolved_point

Rejected:
- too_micro
- too_contextual
- too_weak_for_phase1
- low_retrievability
- low_story_value
- non_independent
- duplicate_or_near_duplicate

Deferred:
- borderline_phase1_value
- needs_manual_review
- unclear_retrievability
- possibly_mergeable

allowed difficulty:
- easy
- medium
- hard

allowed evidence_expectation:
- high
- medium
- low

allowed priority:
- high
- medium
- low

processable の意味：
- true: item 段階へ進めやすい
- false: 現段階では item 段階へ進めにくい

出力は JSON のみ。
説明文は絶対に出力しないこと。
""".strip()


OUTPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "candidateability": {
            "type": "string",
            "enum": ["accepted", "rejected", "deferred"]
        },
        "candidate_reason": {
            "type": "string"
        },
        "processable": {
            "type": "boolean"
        },
        "difficulty": {
            "type": "string",
            "enum": ["easy", "medium", "hard"]
        },
        "evidence_expectation": {
            "type": "string",
            "enum": ["high", "medium", "low"]
        },
        "priority": {
            "type": "string",
            "enum": ["high", "medium", "low"]
        }
    },
    "required": [
        "candidateability",
        "candidate_reason",
        "processable",
        "difficulty",
        "evidence_expectation",
        "priority"
    ]
}


# =========================
# User Prompt / 用户提示词
# =========================
def build_user_prompt(claim: Dict[str, Any]) -> str:
    """1件の claim 用の user prompt を作る / 为单条 claim 构建 user prompt"""
    claim_json = json.dumps(claim, ensure_ascii=False, indent=2)

    return f"""以下の claim を candidate selection の観点から判定してください。

重要：
- この段階は final selection ではなく、中程度の強さの candidate 選別です
- 明らかに Phase1 価値が低いものだけを除外してください
- claim_text は絶対に変更しないでください
- source_text も絶対に変更しないでください
- この段階では rewrite は行いません
- candidateability と candidate 属性だけを判定してください

Input claim:
{claim_json}

以下の JSON スキーマに厳密に従って、JSON のみを出力してください。"""


# =========================
# OpenAI 呼び出し / 调用 OpenAI
# =========================
def judge_candidate_with_llm(claim: Dict[str, Any]) -> Dict[str, Any]:
    """LLM を用いて candidate 判定を行う / 使用 LLM 进行 candidate 判定"""
    user_prompt = build_user_prompt(claim)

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
                "name": "phase1_candidate_judgement",
                "strict": True,
                "schema": OUTPUT_SCHEMA,
            }
        },
    )

    return json.loads(response.output_text)


# =========================
# 後処理 / 后处理
# =========================
def postprocess_candidate_decision(claim: Dict[str, Any], decision: Dict[str, Any]) -> Dict[str, Any]:
    """
    candidate 判定結果を軽く補正する
    / 对 candidate 判定结果做轻量修正
    """
    # rejected / deferred なのに processable=True は不自然なので false に寄せる
    # / rejected / deferred 却 processable=True 不太合理，自动改为 false
    if decision["candidateability"] in {"rejected", "deferred"}:
        decision["processable"] = False

    # accepted なのに evidence_expectation=low かつ priority=low はかなり弱いので
    # needs_manual_review に寄せてもよいが、ここでは触りすぎない
    # / accepted 但证据预期低且优先级低时可能偏弱，这里先不自动强改

    return decision


# =========================
# candidate レコード構築 / 构建 candidate 记录
# =========================
def build_candidate_record(
    claim: Dict[str, Any],
    decision: Dict[str, Any],
    candidate_id: str | None = None,
) -> Dict[str, Any]:
    """
    claim と判定結果から candidate record を作る
    / 根据 claim 与判定结果构建 candidate record
    """
    record = {
        "claim_id": claim.get("claim_id"),
        "source_id": claim.get("source_id"),
        "category": claim.get("category"),

        "claim_text": claim.get("claim_text"),
        "claim_type": claim.get("claim_type"),
        "subject": claim.get("subject"),
        "predicate": claim.get("predicate"),
        "object": claim.get("object"),

        "candidateability": decision.get("candidateability"),
        "candidate_reason": decision.get("candidate_reason"),
        "processable": decision.get("processable"),
        "difficulty": decision.get("difficulty"),
        "evidence_expectation": decision.get("evidence_expectation"),
        "priority": decision.get("priority"),

        "source_text": claim.get("source_text"),
        "raw_path": claim.get("raw_path"),
        "chapter": claim.get("chapter"),
        "title": claim.get("title"),
        "chunk_id": claim.get("chunk_id"),
        "metadata": claim.get("metadata", {}),
    }

    if candidate_id is not None:
        record["candidate_id"] = candidate_id

    return record


# =========================
# summary 作成 / 生成 summary
# =========================
def build_summary(
    accepted_candidates: List[Dict[str, Any]],
    rejected_claims: List[Dict[str, Any]],
    deferred_claims: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """candidate summary を生成する / 生成 candidate summary"""
    accepted_by_category = Counter()
    accepted_by_reason = Counter()
    accepted_by_difficulty = Counter()
    accepted_by_priority = Counter()
    accepted_by_evidence = Counter()

    rejected_by_category = Counter()
    rejected_by_reason = Counter()

    deferred_by_category = Counter()
    deferred_by_reason = Counter()

    for item in accepted_candidates:
        accepted_by_category[item["category"]] += 1
        accepted_by_reason[item["candidate_reason"]] += 1
        accepted_by_difficulty[item["difficulty"]] += 1
        accepted_by_priority[item["priority"]] += 1
        accepted_by_evidence[item["evidence_expectation"]] += 1

    for item in rejected_claims:
        rejected_by_category[item["category"]] += 1
        rejected_by_reason[item["candidate_reason"]] += 1

    for item in deferred_claims:
        deferred_by_category[item["category"]] += 1
        deferred_by_reason[item["candidate_reason"]] += 1

    return {
        "accepted_total": len(accepted_candidates),
        "rejected_total": len(rejected_claims),
        "deferred_total": len(deferred_claims),

        "accepted_by_category": dict(accepted_by_category),
        "accepted_by_reason": dict(accepted_by_reason),
        "accepted_by_difficulty": dict(accepted_by_difficulty),
        "accepted_by_priority": dict(accepted_by_priority),
        "accepted_by_evidence_expectation": dict(accepted_by_evidence),

        "rejected_by_category": dict(rejected_by_category),
        "rejected_by_reason": dict(rejected_by_reason),

        "deferred_by_category": dict(deferred_by_category),
        "deferred_by_reason": dict(deferred_by_reason),
    }


# =========================
# メイン処理 / 主处理
# =========================
def main() -> None:
    """claims.json から candidate を構築する / 从 claims.json 构建 candidates"""
    claims = load_json(INPUT_CLAIMS_PATH)

    accepted_candidates: List[Dict[str, Any]] = []
    rejected_claims: List[Dict[str, Any]] = []
    deferred_claims: List[Dict[str, Any]] = []

    candidate_index = 1

    for idx, claim in enumerate(claims, start=1):
        try:
            raw_decision = judge_candidate_with_llm(claim)
            decision = postprocess_candidate_decision(claim, raw_decision)

            if decision["candidateability"] == "accepted":
                record = build_candidate_record(claim, decision, make_candidate_id(candidate_index))
                accepted_candidates.append(record)
                candidate_index += 1
            elif decision["candidateability"] == "rejected":
                record = build_candidate_record(claim, decision, None)
                rejected_claims.append(record)
            else:
                record = build_candidate_record(claim, decision, None)
                deferred_claims.append(record)

            print(
                f"[{idx}/{len(claims)}] "
                f"{claim.get('claim_id')} -> {decision['candidateability']} "
                f"({decision.get('candidate_reason')})"
            )

        except Exception as e:
            fallback = {
                "candidateability": "deferred",
                "candidate_reason": "needs_manual_review",
                "processable": False,
                "difficulty": "hard",
                "evidence_expectation": "low",
                "priority": "low",
            }
            record = build_candidate_record(claim, fallback, None)
            deferred_claims.append(record)
            print(f"[{idx}/{len(claims)}] {claim.get('claim_id')} -> ERROR: {e}")

    summary = build_summary(accepted_candidates, rejected_claims, deferred_claims)

    dump_json(OUTPUT_CANDIDATES_PATH, accepted_candidates)
    dump_json(OUTPUT_REJECTED_PATH, rejected_claims)
    dump_json(OUTPUT_DEFERRED_PATH, deferred_claims)
    dump_json(OUTPUT_SUMMARY_PATH, summary)

    print("Done.")
    print(f"accepted = {len(accepted_candidates)}")
    print(f"rejected = {len(rejected_claims)}")
    print(f"deferred = {len(deferred_claims)}")


if __name__ == "__main__":
    main()