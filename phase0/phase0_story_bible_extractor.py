import json
import time
import re
from collections import defaultdict
from pathlib import Path
from openai import OpenAI

# ============================
# モデル設定
# ============================
MODEL_NAME = "gpt-4o"
client = OpenAI()

# ============================
# パス設定
# ============================
BASE_DIR = Path(__file__).resolve().parent
CHUNK_PATH = BASE_DIR / "phase0_chunks.json"
OUTPUT_PATH = BASE_DIR / "story_bible_phase0_A.json"

# ============================
# Story Bible schema
# ============================
def empty_story_bible():
    return {
        "characters": [],
        "organizations": [],
        "terms": [],
        "relations": [],
        "events": [],
        "unresolved_mentions": [],
        "world_constraints": []
    }

# ============================
# Normalization helpers
# ============================
HONORIFICS = ["さん", "様", "さま", "殿", "どの", "陛下", "閣下", "卿"]
BRACKETS = [
    ("〈", "〉"), ("《", "》"), ("「", "」"), ("『", "』"),
    ("（", "）"), ("(", ")"), ("[", "]"), ("【", "】"),
]

def _strip_honorifics(s: str) -> str:
    for h in HONORIFICS:
        if s.endswith(h) and len(s) > len(h):
            return s[: -len(h)]
    return s

def normalize_key(s: str) -> str:
    """Lightweight canonicalization for dedup keys."""
    if not isinstance(s, str):
        return ""
    x = s.strip()
    x = re.sub(r"\s+", " ", x)
    x = _strip_honorifics(x)
    # remove surrounding brackets like 〈黒衛兵〉 -> 黒衛兵
    for l, r in BRACKETS:
        if x.startswith(l) and x.endswith(r) and len(x) > 2:
            x = x[1:-1].strip()
    return x

def normalize_desc(s: str) -> str:
    if not isinstance(s, str):
        return ""
    x = s.strip()
    x = re.sub(r"\s+", " ", x)
    return x

# ============================
# Evidence helpers
# ============================
def normalize_evidence(evd_list, chunk_map):
    """
    - keep only dict evidence
    - require chunk_id exists
    - require evidence.text is EXACT substring of chunk text (no paraphrase)
    - attach chapter/title from chunk_map
    - dedup by (chunk_id, text)
    """
    seen = set()
    out = []
    if not isinstance(evd_list, list):
        return out

    for e in evd_list:
        if not isinstance(e, dict):
            continue
        cid = e.get("chunk_id")
        txt = e.get("text")
        if not cid or not isinstance(txt, str):
            continue
        if cid not in chunk_map:
            continue

        original = chunk_map[cid]["text"]
        if txt.strip() == "" or txt not in original:
            # evidence must be verbatim substring
            continue

        k = (cid, txt)
        if k in seen:
            continue
        seen.add(k)
        out.append({
            "chunk_id": cid,
            "chapter": chunk_map[cid]["chapter"],
            "title": chunk_map[cid]["title"],
            "text": txt
        })
    return out

# ============================
# Merge helpers (sections)
# ============================
def merge_items(target_list, new_items, key_func, chunk_map, key_field_hint=None):
    """
    Merge dict items by normalized key (from key_func(item)).
    Evidence is merged and deduped.
    Items without valid evidence are dropped.
    """
    if not isinstance(new_items, list):
        return

    existing = {}
    for it in target_list:
        if not isinstance(it, dict):
            continue
        k = key_func(it)
        if k:
            existing[k] = it

    for it in new_items:
        if not isinstance(it, dict):
            continue

        # evidence validate + normalize
        it["evidence"] = normalize_evidence(it.get("evidence", []), chunk_map)
        if len(it["evidence"]) == 0:
            continue  # hard gate

        k = key_func(it)
        if not k:
            continue

        if k in existing:
            merged_evd = existing[k].get("evidence", []) + it["evidence"]
            existing[k]["evidence"] = normalize_evidence(merged_evd, chunk_map)
        else:
            # keep a hint field if missing (optional)
            if key_field_hint and key_field_hint not in it:
                it[key_field_hint] = it.get(key_field_hint, "")
            target_list.append(it)
            existing[k] = it

def merge_relations(target_list, new_items, chunk_map):
    """
    relation schema:
      {"source": "...", "target": "...", "relation": "ally|authority|adversary|creator|target", "evidence":[...]}
    merge key: (src_norm, relation, dst_norm)
    """
    def rkey(it):
        src = normalize_key(it.get("source", ""))
        dst = normalize_key(it.get("target", ""))
        rel = it.get("relation", "")
        if not src or not dst or rel not in ["ally", "authority", "adversary", "creator", "target"]:
            return ""
        return f"{src}||{rel}||{dst}"

    # validate and merge
    merge_items(target_list, new_items, rkey, chunk_map)

def merge_events(target_list, new_items, chunk_map):
    """
    event schema:
      {"description":"...", "participants":[...], "evidence":[...]}
    merge key: normalized description (optionally could include participants)
    """
    def ekey(it):
        desc = normalize_desc(it.get("description", ""))
        if not desc:
            return ""
        return desc

    # participants normalize (optional)
    if isinstance(new_items, list):
        for it in new_items:
            if isinstance(it, dict) and isinstance(it.get("participants"), list):
                it["participants"] = [normalize_key(x) for x in it["participants"] if isinstance(x, str) and normalize_key(x)]

    merge_items(target_list, new_items, ekey, chunk_map)

# ============================
# Prompt (episode-level)
# ============================
def build_episode_prompt(chapter: str, title: str, chunks_in_episode: list) -> str:
    """
    chunks_in_episode: list of dicts with chunk_id/text
    """
    # Provide chunks with ids so evidence can reference exact text per chunk.
    chunks_text = []
    for c in chunks_in_episode:
        chunks_text.append(f"[{c['chunk_id']}]\n{c['text']}")
    joined_chunks = "\n\n".join(chunks_text)

    return (
        "あなたは物語テキストから明示的な事実情報のみを抽出する情報抽出システムです。\n"
        "創作・要約・解釈・推測は一切行わず、原文に書かれている内容のみを構造化してください。\n\n"

        f"【対象】chapter: {chapter}\n"
        f"【対象】title: {title}\n\n"

        "【超重要：証拠ルール】\n"
        "- すべての項目は evidence を必ず持つ（空は禁止）\n"
        "- evidence は必ず、下に提示した【テキスト】の一部を“逐字”で切り出した文字列だけを入れる\n"
        "- 言い換え・要約・補完は禁止\n"
        "- evidence の形式は必ず以下：\n"
        '  {"chunk_id":"chunk_....","text":"原文そのまま（抜粋可）"}\n\n'

        "【基本原則】\n"
        "- 原文に明示されていない情報は出力しない\n"
        "- 心理状態・目的・評価は記載しない\n"
        "- 伏線であると判断しない\n"
        "- 同一人物・同一用語・同一事実は重複登録しない（同義は統合）\n\n"

        "【数量制限（発散防止）】\n"
        "- characters <= 10\n"
        "- organizations <= 8\n"
        "- terms <= 10\n"
        "- relations <= 8\n"
        "- events <= 5\n"
        "- world_constraints <= 5\n"
        "- unresolved_mentions <= 5\n\n"

        "【分類ルール】\n"
        "- 長期的な歴史説明・世界背景・一般的事実は events ではなく world_constraints\n"
        "- 一度きりの具体的出来事のみ events\n"
        "- 抽象的名称・概念は unresolved_mentions にせず terms\n"
        "- unresolved_mentions は“本文中で正体/意味が説明されていない具体的対象”のみ\n\n"

        "【relations の種類】\n"
        "- ally / authority / adversary / creator / target のみ\n"
        "- 関係語がなくても、行動や発言から直接関係が明示されていれば抽出\n\n"

        "【出力ルール（厳守）】\n"
        "- JSON のみ出力（説明文・コメント・コードブロック禁止）\n"
        "- events の各要素は必ず description を用いる\n"
        "- world_constraints の各要素は必ず rule を用いる\n"
        "- unresolved_mentions の各要素は必ず mention を用いる\n\n"

        "【JSON構造】\n"
        "{\n"
        '  "characters": [ {"name": "...", "evidence":[{"chunk_id":"...","text":"..."}]} ],\n'
        '  "organizations": [ {"name": "...", "evidence":[{"chunk_id":"...","text":"..."}]} ],\n'
        '  "terms": [ {"name": "...", "evidence":[{"chunk_id":"...","text":"..."}]} ],\n'
        '  "relations": [ {"source":"...","target":"...","relation":"ally|authority|adversary|creator|target","evidence":[{"chunk_id":"...","text":"..."}]} ],\n'
        '  "events": [ {"description":"...","participants":["..."],"evidence":[{"chunk_id":"...","text":"..."}]} ],\n'
        '  "unresolved_mentions": [ {"mention":"...","evidence":[{"chunk_id":"...","text":"..."}]} ],\n'
        '  "world_constraints": [ {"rule":"...","evidence":[{"chunk_id":"...","text":"..."}]} ]\n'
        "}\n\n"

        "【テキスト】\n"
        f"{joined_chunks}\n"
    )

# ============================
# OpenAI call + robust JSON parse
# ============================
def call_llm_json(prompt: str, max_retry: int = 2):
    for attempt in range(max_retry):
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a JSON generator. Output valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            # If your SDK supports it, uncomment to hard-enforce JSON:
            # response_format={"type": "json_object"},
        )

        text = resp.choices[0].message.content.strip()

        # code block guard
        if text.startswith("```"):
            text = text.split("```")[1].strip()
            if text.startswith("json"):
                text = text[4:].strip()

        try:
            return json.loads(text)
        except Exception:
            # one repair attempt: ask model to output only fixed JSON
            if attempt == max_retry - 1:
                raise
            fix_prompt = (
                "次の出力はJSONとして壊れています。内容は変えず、JSONとして正しい形式に直してJSONのみ出力してください。\n\n"
                f"{text}"
            )
            prompt = fix_prompt
            time.sleep(0.4)

    raise RuntimeError("Failed to get valid JSON")

# ============================
# Main extraction (episode-level) + global merge
# ============================
def extract_story_bible_phase0_episode_level(chunks):
    # Build chunk_map
    chunk_map = {}
    for c in chunks:
        cid = c.get("chunk_id")
        if not cid:
            continue
        chunk_map[cid] = {
            "chapter": c.get("chapter", ""),
            "title": c.get("title", ""),
            "text": c.get("text", "")
        }

    # Group by (chapter, title)
    groups = defaultdict(list)
    for c in chunks:
        chapter = c.get("chapter", "")
        title = c.get("title", "")
        cid = c.get("chunk_id", "")
        txt = c.get("text", "")
        if not cid or not txt:
            continue
        groups[(chapter, title)].append({"chunk_id": cid, "text": txt})

    merged = empty_story_bible()

    keys = list(groups.keys())
    print("エピソード数:", len(keys))

    for idx, (chapter, title) in enumerate(keys, 1):
        episode_chunks = groups[(chapter, title)]
        print(f"処理中 {idx}/{len(keys)} : {chapter} / {title} (chunks={len(episode_chunks)})")

        prompt = build_episode_prompt(chapter, title, episode_chunks)
        episode_result = call_llm_json(prompt)

        # ---- merge sections with validation ----
        merge_items(
            merged["characters"],
            episode_result.get("characters", []),
            key_func=lambda it: normalize_key(it.get("name", "")),
            chunk_map=chunk_map
        )
        merge_items(
            merged["organizations"],
            episode_result.get("organizations", []),
            key_func=lambda it: normalize_key(it.get("name", "")),
            chunk_map=chunk_map
        )
        merge_items(
            merged["terms"],
            episode_result.get("terms", []),
            key_func=lambda it: normalize_key(it.get("name", "")),
            chunk_map=chunk_map
        )
        merge_items(
            merged["unresolved_mentions"],
            episode_result.get("unresolved_mentions", []),
            key_func=lambda it: normalize_key(it.get("mention", "")),
            chunk_map=chunk_map
        )
        merge_items(
            merged["world_constraints"],
            episode_result.get("world_constraints", []),
            key_func=lambda it: normalize_desc(it.get("rule", "")),
            chunk_map=chunk_map
        )

        merge_relations(merged["relations"], episode_result.get("relations", []), chunk_map)
        merge_events(merged["events"], episode_result.get("events", []), chunk_map)

        # rate limit guard
        time.sleep(0.4)

    return merged

# ============================
# Run
# ============================
def main():
    print("Phase0 chunks 読み込み:", CHUNK_PATH)
    with open(CHUNK_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print("入力 chunk 数:", len(chunks))
    story_bible = extract_story_bible_phase0_episode_level(chunks)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(story_bible, f, ensure_ascii=False, indent=2)

    print("Story Bible 保存完了:", OUTPUT_PATH)

if __name__ == "__main__":
    main()