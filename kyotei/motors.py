"""モーターの良し悪し（機力）を、公式データの過去レースから数字にする。

出走表に載っている「モーター2連率」は、乗った選手の強さがそのまま混ざった数字で、しかも直近の調子は分からない。
ここでは場ごと・モーター番号ごとに、過去レースの

  - 着順の良さ … そのコースの平均着順より何着ぶん良かったか。乗った選手のふだんの成績を差し引く
  - 展示タイム … 同じレースの6艇の平均より何秒速かったか。乗った選手のふだんの展示タイムを差し引く

を、新しいレースほど重く（30日で半分、直近用は7日で半分）ためていく。選手の力を差し引くので、
「強い選手が乗っていたから成績が良いだけ」のモーターと、本当に出ているモーターを分けられる。

  帳面（book）: {"until": 最後に反映した日, "motors": {...}, "racers": {...}, "pairs": {...}, "reset": {...}}

学習（scripts/train_model.py）が帳面を kyotei/motor_stats.json に保存し、アプリは起動後に
その日の前日までのレースを Boatrace Open API から足して最新にする（service.motor_book）。
特徴量に使うのは「前日までのレース」だけなので、学習と本番で同じ条件になる。
"""
from __future__ import annotations

import datetime
import json
import os

from . import openapi

STATS_PATH = os.path.join(os.path.dirname(__file__), "motor_stats.json")

HALF_SLOW = 30.0   # 近況をためる半減期（日）
HALF_FAST = 7.0    # 直近（ほぼ今節）用の半減期（日）
K_PERF = 8.0       # レース数が少ない時に平均（0）へ寄せる強さ
K_EXD = 6.0
K_EXD_FAST = 3.0
K_PAIR = 2.0
K_RACER = 10.0
PAIR_DAYS = 6      # 「今節」とみなす日数
RESET_ZERO_FRAC = 0.5   # その場のモーター2連率が半分以上 0 なら、モーターを入れ替えた節とみなす
RESET_GAP_DAYS = 45
# コース別の平均着順（1年分の実績）。model.BASE_PLACE と同じ値
BASE_PLACE = [2.03, 3.26, 3.355, 3.627, 3.951, 4.6]

# 総合点（下の score）で5段階に分ける境目。学習時点で記録のある全モーター（約1,450基）のうち、上位15% / 35% / 65% / 85% にあたる
GRADE_CUTS = [(0.164, "◎", "とても良い"), (0.058, "○", "良い"), (-0.077, "－", "ふつう"), (-0.184, "△", "やや弱い")]
GRADE_LOW = ("×", "弱い")
# 総合点の重み（データ予想モデルが学習した重みに合わせてある）
W_PERF, W_EXD, W_EXD_FAST = 0.37, 6.4, 3.6
MIN_STARTS = 4.0   # これより少ないと「データ不足」


def _pos(v) -> bool:
    try:
        return float(v) > 0
    except (TypeError, ValueError):
        return False


def new_book() -> dict:
    return {"until": 0, "motors": {}, "racers": {}, "pairs": {}, "reset": {}}


def ordinal(hd: str) -> int:
    hd = hd.replace("-", "")
    return datetime.date(int(hd[:4]), int(hd[4:6]), int(hd[6:8])).toordinal()


def hd_of(dord: int) -> str:
    return datetime.date.fromordinal(dord).strftime("%Y%m%d")


def _decayed(row, dord):
    """[n, 着順の合計, 展示n, 展示の合計, 直近の展示n, 直近の展示の合計, 最終日] を dord 時点の重みに直す。"""
    days = max(dord - row[6], 0)
    fs, ff = 0.5 ** (days / HALF_SLOW), 0.5 ** (days / HALF_FAST)
    return [row[0] * fs, row[1] * fs, row[2] * fs, row[3] * fs, row[4] * ff, row[5] * ff]


def update_day(book: dict, programs: list, previews: list, results: list, dord: int) -> None:
    """1日ぶんのレース（Boatrace Open API の形）を帳面に足す。同じ日を2回足しても変わらない。"""
    if dord <= book.get("until", 0):
        return
    motors, racers, pairs, reset = book["motors"], book["racers"], book["pairs"], book["reset"]
    # モーターの入れ替え: その場の記録を捨てる（番号は同じでも別のモーターになるため）
    cnt = {}
    for rec in programs:
        c = cnt.setdefault(int(rec["race_stadium_number"]), [0, 0])
        for b in rec.get("boats") or []:
            c[1] += 1
            c[0] += not b.get("racer_assigned_motor_top_2_percent")
    for jcd, (zero, n) in cnt.items():
        if n and zero / n > RESET_ZERO_FRAC and dord - reset.get(str(jcd), 0) > RESET_GAP_DAYS:
            reset[str(jcd)] = dord
            prefix = f"{jcd}-"
            for k in [k for k in motors if k.startswith(prefix)]:
                del motors[k]

    pv_by = {openapi.race_key(r): r for r in previews}
    res_by = {openapi.race_key(r): r for r in results}
    for rec in sorted(programs, key=lambda r: (r["race_stadium_number"], r["race_number"])):
        key = openapi.race_key(rec)
        res = res_by.get(key)
        if res is None:
            continue
        jcd = int(rec["race_stadium_number"])
        motor_of = {b.get("racer_boat_number"): b.get("racer_assigned_motor_number") for b in rec.get("boats") or []}
        ex_of = {b.get("racer_boat_number"): b.get("racer_exhibition_time")
                 for b in (pv_by.get(key) or {}).get("boats") or []}
        exs = [v for v in ex_of.values() if v]
        ex_mean = sum(exs) / len(exs) if len(exs) >= 4 else None
        for b in res.get("boats") or []:
            bn, tb = b.get("racer_boat_number"), b.get("racer_number")
            mno = motor_of.get(bn)
            if not (tb and mno):
                continue
            c, p = b.get("racer_course_number"), b.get("racer_place_number")
            base = racers.setdefault(str(tb), [0, 0.0, 0, 0.0])
            d_perf = d_ex = None
            if c and p and 1 <= c <= 6 and 1 <= p <= 6:
                raw = BASE_PLACE[c - 1] - p
                d_perf = raw - base[1] / (base[0] + K_RACER)
                base[0] += 1
                base[1] = round(base[1] + raw, 3)
            ex = ex_of.get(bn)
            if ex and ex_mean:
                raw = ex_mean - ex
                d_ex = raw - base[3] / (base[2] + K_RACER)
                base[2] += 1
                base[3] = round(base[3] + raw, 4)
                pairs.setdefault(f"{jcd}-{mno}-{tb}", []).append([dord, round(raw, 4)])
            if d_perf is None and d_ex is None:
                continue
            mk = f"{jcd}-{mno}"
            row = motors.get(mk)
            vals = _decayed(row, dord) if row else [0.0] * 6
            if d_perf is not None:
                vals[0] += 1
                vals[1] += d_perf
            if d_ex is not None:
                vals[2] += 1
                vals[3] += d_ex
                vals[4] += 1
                vals[5] += d_ex
            motors[mk] = [round(v, 4) for v in vals] + [dord]
    for k in [k for k, v in pairs.items() if dord - v[-1][0] > PAIR_DAYS]:
        del pairs[k]
    book["until"] = dord


def lookup(book: dict | None, jcd, motor_no, toban, dord: int, fresh: bool = False) -> dict | None:
    """そのモーターの近況。帳面が無い・モーター番号が無い時は None。

    fresh=True は「出走表のモーター2連率・3連率がどちらも0＝入れ替えたばかりの新しいモーター」。
    同じ番号の前のモーターの記録を使わないよう、記録なしとして扱う。
    """
    if not book or not motor_no:
        return None
    row = None if fresh else book["motors"].get(f"{int(jcd)}-{int(motor_no)}")
    out = {"n": 0.0, "perf": 0.0, "exd": 0.0, "exd_fast": 0.0, "pair": 0.0, "pair_n": 0, "new": True}
    if row:
        n, sp, ne, se, nf, sf = _decayed(row, dord)
        out.update(n=n, perf=sp / (n + K_PERF), exd=se / (ne + K_EXD), exd_fast=sf / (nf + K_EXD_FAST), new=n < 3)
    p = [] if fresh else [x for (do, x) in book["pairs"].get(f"{int(jcd)}-{int(motor_no)}-{toban}", [])
                          if 0 <= dord - do <= PAIR_DAYS]
    if p:
        out.update(pair=sum(p) / (len(p) + K_PAIR), pair_n=len(p))
    out["score"] = W_PERF * out["perf"] + W_EXD * out["exd"] + W_EXD_FAST * out["exd_fast"]
    out["mark"], out["label"] = grade(out)
    return out


def grade(h: dict) -> tuple[str, str]:
    if h["n"] < MIN_STARTS:
        return "？", "データ不足"
    for cut, mark, label in GRADE_CUTS:
        if h["score"] >= cut:
            return mark, label
    return GRADE_LOW


def attach(race: dict, book: dict | None, dord: int | None = None) -> dict:
    """各艇に motor_hist（モーターの近況）を付ける。"""
    if dord is None:
        dord = ordinal(race["date"])
    # モーターを入れ替えた節の初日は、帳面にまだ前のモーターの記録が残っている。出走表のモーター2連率が
    # ほとんどの艇で 0（＝新しいモーター）で、帳面が入れ替えをまだ知らない時は、記録なしとして扱う
    zero = sum(1 for b in race["boats"] if not (_pos(b.get("motor_2")) or _pos(b.get("motor_3"))))
    known = bool(book) and dord - book["reset"].get(str(int(race["jcd"])), 0) <= RESET_GAP_DAYS
    fresh = zero >= 4 and not known
    for b in race["boats"]:
        b["motor_hist"] = lookup(book, race["jcd"], b.get("motor_no"), b.get("toban"), dord, fresh)
    race["motor_until"] = hd_of(book["until"]) if book and book.get("until") else ""
    return race


_stats_cache: dict = {}


def load_book(path: str = STATS_PATH) -> dict:
    """学習時に保存した帳面。無ければ空の帳面。"""
    if path not in _stats_cache:
        try:
            with open(path, encoding="utf-8") as f:
                _stats_cache[path] = json.load(f)
        except (OSError, ValueError):
            _stats_cache[path] = new_book()
    return _stats_cache[path]


def save_book(book: dict, path: str = STATS_PATH) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(book, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------------------
# 人に見せる形（画面と、AIに渡す資料の両方で使う）
# ---------------------------------------------------------------------------
def describe(h: dict | None) -> str:
    """1艇ぶんのモーターの近況を1行の文にする。"""
    if h is None:
        return "記録を読めませんでした"
    if h["n"] < MIN_STARTS:
        return "評価？（データ不足。入れ替えたばかりか、出走が少ないモーター）"
    txt = (f"評価{h['mark']}（{h['label']}） 着順の良さ{h['perf']:+.2f}着 "
           f"展示タイム{h['exd']:+.3f}秒（直近{h['exd_fast']:+.3f}秒）")
    if h.get("pair_n"):
        txt += f" 今節この選手で{h['pair']:+.3f}秒/{h['pair_n']}走"
    return txt + f" 記録約{h['n']:.0f}走ぶん"


def check(race: dict, favorite: int | None = None) -> dict:
    """6艇のモーターの良し悪しをまとめる。favorite は本命の艇番（弱いモーターなら注意を出す）。

    戻り値: {"good": [艇番], "weak": [艇番], "unknown": [艇番], "warning": 注意の文 or "", "headline": 一言}
    """
    good, weak, unknown = [], [], []
    for b in race["boats"]:
        h = b.get("motor_hist")
        if h is None or h["n"] < MIN_STARTS:
            unknown.append(b["boat"])
        elif h["mark"] in ("◎", "○"):
            good.append(b["boat"])
        elif h["mark"] in ("△", "×"):
            weak.append(b["boat"])
    marks = {b["boat"]: (b.get("motor_hist") or {}).get("mark", "？") for b in race["boats"]}
    if len(unknown) == len(race["boats"]):
        headline = "モーターの記録がまだありません（入れ替えたばかりの節です）。展示タイムと今節の成績で判断してください。"
    else:
        parts = []
        if good:
            parts.append("良い: " + " ".join(f"{n}号艇{marks[n]}" for n in good))
        if weak:
            parts.append("弱い: " + " ".join(f"{n}号艇{marks[n]}" for n in weak))
        if unknown:
            parts.append("データ不足: " + " ".join(f"{n}号艇" for n in unknown))
        headline = "　／　".join(parts) if parts else "6艇ともモーターはふつう（大きな差なし）"
    warning = ""
    if favorite in weak:
        warning = f"本命の{favorite}号艇はモーターが{marks[favorite]}（弱め）です。過信せず、相手の艇も確認してください。"
    return {"good": good, "weak": weak, "unknown": unknown, "warning": warning, "headline": headline}
