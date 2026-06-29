import json
import re
from pathlib import Path
from difflib import SequenceMatcher
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parent
IN_PATH = BASE_DIR / "story_bible_phase0_A.json"

CANDIDATES_OUT = BASE_DIR / "alias_candidates.json"
ALIAS_MAP_PATH = BASE_DIR / "alias_map.json"
MERGED_OUT = BASE_DIR / "story_bible_phase0_A_aliased.json"

# ---------- normalization ----------
BRACKETS = [
    ("〈", "〉"), ("《", "》"), ("「", "」"), ("『", "』"),
    ("（", "）"), ("(", ")"), ("[", "]"), ("【", "】"),
]
HONORIFICS = ["さん", "様", "さま", "殿", "どの", "陛下", "閣下", "卿"]

def strip_outer_brackets(s: str) -> str:
    x = s.strip()
    for l, r in BRACKETS:
        if x.startswith(l) and x.endswith(r) and len(x) > 2:
            x = x[1:-1].strip()
    return x

def normalize_surface(s: str) -> str:
    """Aggressive normalization for alias detection (NOT necessarily final canonical)."""
    if not isinstance(s, str):
        return ""
    x = s.strip()
    # remove common honorific suffix
    for h in HONORIFICS:
        if x.endswith(h) and len(x) > len(h):
            x = x[: -len(h)]
            break

    x = strip_outer_brackets(x)

    # unify punctuation variants: remove spaces, middle dots, hyphens-like
    x = re.sub(r"\s+", "", x)
    x = x.replace("・", "").replace("･", "")
    x = x.replace("ー", "ー")  # keep long vowel mark (important in JP)
    # remove various hyphens/dashes
    x = re.sub(r"[‐-‒–—―\-]", "", x)
    # remove quotes brackets inside too (light)
    x = x.replace("「", "").replace("」", "").replace("『", "").replace("』", "")
    x = x.replace("〈", "").replace("〉", "").replace("《", "").replace("》", "")
    x = x.replace("【", "").replace("】", "").replace("（", "").replace("）", "")
    x = x.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
    return x

def sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()

# ---------- load ----------
def load_story_bible(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def dump(path: Path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# ---------- step1: propose alias candidates ----------
def collect_names(sb: dict):
    def names_of(section, field="name"):
        out = []
        for it in sb.get(section, []):
            if isinstance(it, dict) and isinstance(it.get(field), str):
                out.append(it[field])
        return out
    return {
        "characters": names_of("characters", "name"),
        "organizations": names_of("organizations", "name"),
        "terms": names_of("terms", "name"),
    }

def build_candidates(names: list[str], threshold: float = 0.86, max_pairs: int = 200):
    """
    1) bucket by normalized_surface to catch obvious variants quickly
    2) within each bucket, also do fuzzy pair suggestions
    """
    # bucket by normalized form
    buckets = defaultdict(list)
    for n in names:
        k = normalize_surface(n)
        if k:
            buckets[k].append(n)

    candidates = []
    seen_pair = set()

    # A) exact normalized collisions => strong candidates
    for k, group in buckets.items():
        if len(group) >= 2:
            uniq = sorted(set(group))
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    a, b = uniq[i], uniq[j]
                    pk = (a, b)
                    if pk not in seen_pair:
                        seen_pair.add(pk)
                        candidates.append({
                            "a": a, "b": b,
                            "reason": "same_normalized_surface",
                            "score": 1.0
                        })

    # B) fuzzy on normalized surfaces (limit work)
    uniq_names = sorted(set(names))
    norm = {n: normalize_surface(n) for n in uniq_names}

    # simple O(n^2) but OK for few hundred; if huge, we can optimize later
    for i in range(len(uniq_names)):
        for j in range(i + 1, len(uniq_names)):
            a, b = uniq_names[i], uniq_names[j]
            na, nb = norm[a], norm[b]
            if not na or not nb:
                continue

            # skip if already strong candidate
            if (a, b) in seen_pair:
                continue

            # quick filter by first char to reduce noise (optional)
            if na[0] != nb[0]:
                continue

            score = sim(na, nb)
            if score >= threshold:
                seen_pair.add((a, b))
                candidates.append({
                    "a": a, "b": b,
                    "reason": "fuzzy_normalized_surface",
                    "score": round(score, 4),
                    "na": na,
                    "nb": nb,
                })
                if len(candidates) >= max_pairs:
                    break
        if len(candidates) >= max_pairs:
            break

    # sort: strongest first
    candidates.sort(key=lambda x: x.get("score", 0), reverse=True)
    return candidates

def propose_aliases():
    sb = load_story_bible(IN_PATH)
    all_names = collect_names(sb)

    out = {}
    for sec, names in all_names.items():
        if sec == "characters":
           out[sec] = build_candidates(names, threshold=0.70)
        else:
           out[sec] = build_candidates(names)

    dump(CANDIDATES_OUT, out)
    print("Wrote:", CANDIDATES_OUT)

# ---------- step2: apply alias map ----------
def build_alias_resolver(alias_map: dict) -> dict:
    """
    alias_map format:
      {
        "characters": {"ホーグル": "ホーゲル", ...},
        "organizations": {"親衛隊〈黒衛兵〉": "黒衛兵", ...},
        "terms": {"スクラップ・ブレード": "スクラップブレード", ...}
      }
    Also applies normalization pass for keys.
    """
    resolver = {"characters": {}, "organizations": {}, "terms": {}}
    for sec in resolver.keys():
        m = alias_map.get(sec, {}) if isinstance(alias_map.get(sec, {}), dict) else {}
        for k, v in m.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                resolver[sec][k.strip()] = v.strip()
    return resolver

def resolve_name(name: str, resolver: dict, sec: str) -> str:
    if not isinstance(name, str):
        return name
    x = name.strip()
    # exact mapping first
    if x in resolver.get(sec, {}):
        return resolver[sec][x]
    # also try bracket-stripped variant mapping (helps 〈黒衛兵〉)
    bx = strip_outer_brackets(x)
    if bx in resolver.get(sec, {}):
        return resolver[sec][bx]
    return x

def merge_evidence(e1, e2):
    seen = set()
    out = []
    for e in (e1 or []) + (e2 or []):
        if not isinstance(e, dict):
            continue
        cid = e.get("chunk_id")
        txt = e.get("text")
        if cid and txt:
            k = (cid, txt)
            if k not in seen:
                seen.add(k)
                out.append(e)
    return out

def merge_section_by_name(items: list[dict], sec: str, resolver: dict):
    merged = {}
    order = []
    for it in items:
        if not isinstance(it, dict):
            continue
        n = it.get("name")
        if not isinstance(n, str) or not n.strip():
            continue
        canon = resolve_name(n, resolver, sec)

        if canon not in merged:
            merged[canon] = dict(it)
            merged[canon]["name"] = canon
            order.append(canon)
        else:
            merged[canon]["evidence"] = merge_evidence(merged[canon].get("evidence"), it.get("evidence"))

    return [merged[k] for k in order]

def apply_aliases():
    sb = load_story_bible(IN_PATH)

    with open(ALIAS_MAP_PATH, "r", encoding="utf-8") as f:
        alias_map = json.load(f)
    resolver = build_alias_resolver(alias_map)

    # 1) merge entities
    sb["characters"] = merge_section_by_name(sb.get("characters", []), "characters", resolver)
    sb["organizations"] = merge_section_by_name(sb.get("organizations", []), "organizations", resolver)
    sb["terms"] = merge_section_by_name(sb.get("terms", []), "terms", resolver)

    # 2) rewrite relations source/target using (characters+orgs+terms) resolver
    #    Here we apply characters first, then orgs, then terms mapping as fallback.
    def rewrite_any(name: str) -> str:
        for sec in ["characters", "organizations", "terms"]:
            new = resolve_name(name, resolver, sec)
            if new != name:
                return new
        # also strip outer brackets to normalize
        return strip_outer_brackets(name.strip()) if isinstance(name, str) else name

    new_rel = []
    for r in sb.get("relations", []):
        if not isinstance(r, dict):
            continue
        src = r.get("source")
        tgt = r.get("target")
        if isinstance(src, str):
            r["source"] = rewrite_any(src)
        if isinstance(tgt, str):
            r["target"] = rewrite_any(tgt)
        new_rel.append(r)
    sb["relations"] = new_rel

    # 3) rewrite event participants
    new_evt = []
    for e in sb.get("events", []):
        if not isinstance(e, dict):
            continue
        ps = e.get("participants")
        if isinstance(ps, list):
            e["participants"] = [rewrite_any(p) for p in ps if isinstance(p, str)]
        new_evt.append(e)
    sb["events"] = new_evt

    dump(MERGED_OUT, sb)
    print("Wrote:", MERGED_OUT)

# ---------- entry ----------
if __name__ == "__main__":
    # Step 1: generate candidates
    # propose_aliases()

    # Step 2: apply confirmed alias_map.json
    apply_aliases()

    print("Uncomment propose_aliases() or apply_aliases() in __main__ and run.")