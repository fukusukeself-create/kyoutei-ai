"""舟券フォーメーションの作成と展開。

フォーメーションとは「1着候補 - 2着候補 - 3着候補」をまとめて指定する買い方。
例: 1 - 2,3 - 2,3,4
    → 1着は1号艇、2着は2か3、3着は2か3か4（同じ艇は重複できない）
    → 1-2-3, 1-2-4, 1-3-2, 1-3-4 の4点
"""
from __future__ import annotations

import itertools

import numpy as np

BOATS = (1, 2, 3, 4, 5, 6)

# 買い方のスタイル: (本線の最大点数, 抑えの最大点数)
STYLES = {
    "的中重視": (12, 8),
    "バランス": (8, 4),
    "少点数": (4, 2),
}
DEFAULT_STYLE = "バランス"

_SUBSETS = [s for n in range(1, 7) for s in itertools.combinations(range(6), n)]
_MASKS = np.zeros((len(_SUBSETS), 6))
for _i, _s in enumerate(_SUBSETS):
    _MASKS[_i, list(_s)] = 1.0
_VALID = np.zeros((6, 6, 6))
for _i, _j, _k in itertools.permutations(range(6), 3):
    _VALID[_i, _j, _k] = 1.0


def _clean(seq) -> list[int]:
    out = []
    for x in seq or []:
        try:
            v = int(x)
        except (TypeError, ValueError):
            continue
        if v in BOATS and v not in out:
            out.append(v)
    return sorted(out)


def normalize(f) -> dict | None:
    """AIが返した買い目などを {first, second, third} の正しい形に整える。成立しなければ None。"""
    if not isinstance(f, dict):
        return None
    out = {"first": _clean(f.get("first")), "second": _clean(f.get("second")), "third": _clean(f.get("third"))}
    if not expand(out):
        return None
    return out


def expand(f) -> list[tuple[int, int, int]]:
    """フォーメーションを1点ずつの買い目（3連単）に展開する。"""
    tickets = []
    for a in f.get("first", []):
        for b in f.get("second", []):
            for c in f.get("third", []):
                if len({a, b, c}) == 3:
                    tickets.append((a, b, c))
    return tickets


def to_text(f) -> str:
    def part(xs):
        return "全" if len(xs) == 6 else ",".join(str(x) for x in xs)
    return f"{part(f['first'])} - {part(f['second'])} - {part(f['third'])}"


def coverage(P, tickets) -> float:
    return float(sum(P[a - 1, b - 1, c - 1] for a, b, c in set(tickets)))


def _sum_over_formations(MA, T):
    """全フォーメーション(1着集合 x 2着集合 x 3着集合)について、含まれる買い目の値 T[i,j,k] の合計を出す。"""
    x = np.tensordot(MA, T, axes=(1, 0))            # (A, 6, 6)
    x = np.einsum("ajk,bj->abk", x, _MASKS)          # (A, B, 6)
    return x @ _MASKS.T                              # (A, B, C)


def best_formation(P, max_points: int, exclude=(), max_first: int = 2, min_gain: float = 0.004):
    """確率 P(6x6x6) のもとで、max_points 点以内で的中確率が最大になるフォーメーションを探す。

    exclude: すでに買っている買い目（抑えは、これと重ならないものだけから選ぶ）
    min_gain: 1点増やすなら最低これだけ確率が増えること（無駄な点数を増やさない）
    """
    Pm = np.array(P, dtype=float) * _VALID
    dup = np.zeros((6, 6, 6))
    for a, b, c in exclude:
        dup[a - 1, b - 1, c - 1] = 1.0
    first_ok = _MASKS.sum(axis=1) <= max_first
    MA = _MASKS[first_ok]
    cov = _sum_over_formations(MA, Pm)
    pts = _sum_over_formations(MA, _VALID)
    score = np.where((pts >= 1) & (pts <= max_points), cov - min_gain * pts, -1.0)
    if len(exclude):
        # すでに買っている買い目と1点でも重なるフォーメーションは使わない（二重買い防止）
        score = np.where(_sum_over_formations(MA, dup) > 0, -1.0, score)
    a, b, c = np.unravel_index(int(np.argmax(score)), score.shape)
    if score[a, b, c] <= 0:
        return None
    subsets_a = [s for s, ok in zip(_SUBSETS, first_ok) if ok]
    f = {
        "first": [x + 1 for x in subsets_a[a]],
        "second": [x + 1 for x in _SUBSETS[b]],
        "third": [x + 1 for x in _SUBSETS[c]],
    }
    return f


def describe(f, P=None, odds=None, label="", exclude=()) -> dict:
    """画面表示用に、点数・買い目一覧・確率などをまとめる。exclude にある買い目は二重買いになるので除く。"""
    skip = set(exclude)
    all_tickets = expand(f)
    tickets = [t for t in all_tickets if t not in skip]
    rows = []
    for t in tickets:
        key = f"{t[0]}-{t[1]}-{t[2]}"
        rows.append({
            "ticket": key,
            "prob": float(P[t[0] - 1, t[1] - 1, t[2] - 1]) if P is not None else None,
            "odds": (odds or {}).get(key),
        })
    if P is not None:
        rows.sort(key=lambda r: -r["prob"])
    return {
        "label": label,
        "formation": f,
        "text": to_text(f),
        "points": len(tickets),
        "dups": len(all_tickets) - len(tickets),
        "tickets": rows,
        "prob": coverage(P, tickets) if P is not None else None,
        "reason": f.get("reason", ""),
    }


def payout_summary(cards, unit: int = 100) -> dict | None:
    """買い目全体について、当たった時の払戻の幅と、トリガミ（当たっても購入額を下回る買い目）を出す。

    オッズが全部の買い目にそろっている時だけ計算する。unit は1点あたりの金額（円）。
    """
    tickets = [t for c in cards for t in c["tickets"]]
    if not tickets or not all(t.get("odds") for t in tickets):
        return None
    stake = len(tickets) * unit
    pays = sorted((t["odds"] * unit, t["ticket"]) for t in tickets)
    trigami = [{"ticket": tk, "payout": pay} for pay, tk in pays if pay < stake]
    prob_known = all(t.get("prob") is not None for t in tickets)
    return {
        "stake": stake,
        "min_payout": pays[0][0],
        "max_payout": pays[-1][0],
        "trigami": trigami,
        # 当たった場合に購入額を上回る確率（＝トリガミでない買い目が当たる確率）
        "profit_prob": sum(t["prob"] for t in tickets if t["odds"] * unit >= stake) if prob_known else None,
        # データ予想の確率どおりに来るとした時の、払戻の期待値 ÷ 購入額
        "expected_return": sum(t["prob"] * t["odds"] * unit for t in tickets) / stake if prob_known else None,
    }


# トリガミ回避で点数を絞っていく段階（本線の最大点数, 抑えの最大点数）
TRIM_STEPS = [(12, 8), (12, 4), (8, 4), (8, 2), (6, 2), (6, 0), (4, 2), (4, 0), (3, 0), (2, 0), (1, 0)]


def _build(P, main_pts: int, sub_pts: int) -> dict:
    main = best_formation(P, main_pts)
    sub = best_formation(P, sub_pts, exclude=expand(main), max_first=2) if (main and sub_pts) else None
    return {"main": main, "sub": sub}


def has_all_odds(odds) -> bool:
    return bool(odds) and len(odds) >= 120 and all(v and v > 0 for v in odds.values())


def favorite_ticket(odds) -> tuple[int, int, int] | None:
    """3連単オッズでいちばん売れている（オッズが最も低い）買い目。オッズがそろっていなければ None。"""
    if not has_all_odds(odds):
        return None
    key = min(odds, key=lambda k: odds[k])
    return tuple(int(x) for x in key.split("-"))


def suggest(P, style: str = DEFAULT_STYLE, odds=None, avoid_trigami: bool = True, skip_favorite: bool = False) -> dict:
    """データ予想で作る買い目（本線＋抑え）。

    オッズが120通りそろっていて avoid_trigami が真なら、「どれが当たっても購入額を上回る」ところまで
    点数を段階的に減らす（トリガミ回避）。確定オッズつき1,380レースの検証では、バランスの買い目で
    当たった時の42%が購入額割れだったのが0%になり、回収率は76.9%→80.4%、1レースあたりの損は約半分になった。
    戻り値の trimmed_from は、絞る前の点数（絞っていなければ None）。

    skip_favorite が真でオッズがそろっていれば、オッズの1番人気の買い目を買わない（戻り値の skipped にその買い目）。
    学習外の確定オッズ1,326レースでは1番人気の3連単の回収率が59%と低かったが、1年分・55,858レースでは76.7%で
    ほかの人気順と変わらなかった（偶然の差）。このため既定では使わない。
    """
    main_pts, sub_pts = STYLES.get(style, STYLES[DEFAULT_STYLE])
    fav = favorite_ticket(odds) if skip_favorite else None
    if fav:
        P = np.array(P, dtype=float)
        P[fav[0] - 1, fav[1] - 1, fav[2] - 1] = 0.0
        P = P / P.sum()
    out = _build(P, main_pts, sub_pts)
    out["trimmed_from"] = None
    out["skipped"] = fav
    if not (avoid_trigami and has_all_odds(odds) and out["main"]):
        return out

    def tickets(f):
        tk = expand(f["main"]) + (expand(f["sub"]) if f["sub"] else [])
        return [t for t in tk if t != fav]

    def is_trigami(f):
        tk = tickets(f)
        return min(odds[f"{a}-{b}-{c}"] for a, b, c in tk) < len(tk)   # 最低オッズ×100円 < 点数×100円

    if not is_trigami(out):
        return out
    full_points = len(tickets(out))
    for mp, sp in TRIM_STEPS:
        if mp > main_pts or sp > sub_pts or (mp, sp) == (main_pts, sub_pts):
            continue
        cand = _build(P, mp, sp)
        if cand["main"] and tickets(cand) and not is_trigami(cand):
            cand["trimmed_from"] = full_points
            cand["skipped"] = fav
            return cand
    return out


def other_bets(P) -> dict:
    """3連単以外の、当たりやすい券種の上位候補。"""
    P = np.asarray(P, dtype=float)
    exacta = {}   # 2連単
    quinella = {}  # 2連複
    trio = {}     # 3連複
    for i, j, k in itertools.permutations(range(6), 3):
        p = P[i, j, k]
        exacta[(i + 1, j + 1)] = exacta.get((i + 1, j + 1), 0.0) + p
        q = tuple(sorted((i + 1, j + 1)))
        quinella[q] = quinella.get(q, 0.0) + p
        t = tuple(sorted((i + 1, j + 1, k + 1)))
        trio[t] = trio.get(t, 0.0) + p
    win = {i + 1: float(P[i].sum()) for i in range(6)}

    def top(d, n, sep):
        items = sorted(d.items(), key=lambda kv: -kv[1])[:n]
        return [{"ticket": sep.join(str(x) for x in (k if isinstance(k, tuple) else (k,))), "prob": float(v)} for k, v in items]

    return {
        "単勝": top(win, 2, ""),
        "2連単": top(exacta, 4, "-"),
        "2連複": top(quinella, 3, "="),
        "3連複": top(trio, 4, "="),
    }


def marks(win, top3) -> dict[int, str]:
    """予想印。◎本命 ○対抗 ▲単穴 △連下"""
    order = sorted(BOATS, key=lambda b: -(win[b - 1] * 2 + top3[b - 1]))
    symbols = ["◎", "○", "▲", "△"]
    return {b: (symbols[i] if i < len(symbols) else "") for i, b in enumerate(order)}
