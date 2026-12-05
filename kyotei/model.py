"""データ予想モデル（統計AI）。

過去レース（出走表・直前情報・結果）から学習した重みを使い、
6艇の 1着 / 2着 / 3着 を順番に確率計算して 3連単120通りの確率を出す。

  1着: 6艇から選ぶ多項ロジット
  2着: 1着艇を除く5艇から選ぶ（1着のコースとの組合せ補正つき）
  3着: 1・2着艇を除く4艇から選ぶ（1着・2着のコースとの組合せ補正つき）

重みは scripts/train_model.py が kyotei/model_weights.json に書き出す。
学習と本番で同じ build_features() を使うので、特徴量のズレは起きない。
"""
from __future__ import annotations

import itertools
import json
import math
import os

import numpy as np

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "model_weights.json")

CLASSES = ["A1", "A2", "B1", "B2"]

FEATURE_NAMES = (
    [f"course{c}" for c in range(1, 7)]
    + ["nat_win", "loc_win", "nat_2", "nat_3"]
    + [f"class_{c}" for c in CLASSES]
    + ["avg_st", "f_count", "motor_2", "motor_3", "boat_2", "weight"]
    + [f"course{c}_x_nat_win" for c in range(1, 7)]
    + ["series_place", "moved_in", "moved_out"]
    + ["crs_win", "crs_top2", "crs_top3", "crs_st", "course1_x_crs_win"]
    # 選手の癖（決まり手の傾向・その場での成績・STのばらつきなど）。値は racer_stats.json の habits から作る
    + ["loc_2", "loc_3", "hb_makuri", "hb_sashi", "hb_makurizashi", "c1_threat_makuri", "c1_threat_sashi",
       "c1_lose_makuri", "c1_lose_sashi"]
    + [f"course{c}_x_in_lose_makuri" for c in range(2, 7)]
    + [f"course{c}_x_in_lose_sashi" for c in range(2, 7)]
    + ["hb_venue", "hb_st_std", "l_count", "age"]
    # モーターの近況（選手の力を差し引いた着順の良さ・展示タイムの速さ）。値は motors.attach が付ける motor_hist から作る
    + ["m_perf", "m_exd", "m_exd_fast", "m_pair"]
    # ---- ここから直前情報（展示）がある時だけ値が入る ----
    + [f"course{c}_x_ex_time" for c in range(1, 7)]
    + ["ex_st", "ex_st_flying", "tilt", "weight_adj"]
    + [f"course{c}_x_tailwind" for c in range(1, 7)]
    + [f"course{c}_x_headwind" for c in range(1, 7)]
    + [f"course{c}_x_crosswind" for c in range(1, 7)]
    + [f"course{c}_x_wave" for c in range(1, 7)]
    + ["st_vs_inner", "ex_time_rank1"]
)
N_FEATURES = len(FEATURE_NAMES)
_IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}
N_PRE_FEATURES = _IDX["course1_x_ex_time"]  # これより前は出走表だけで決まる


# コース別の全国平均（1〜6コースの 1着率 / 2連対率 / 3連対率 / 平均ST）。選手のコース別成績はこれとの差で見る。
BASE_WIN = [0.555, 0.133, 0.129, 0.103, 0.061, 0.019]
BASE_TOP2 = [0.727, 0.386, 0.347, 0.270, 0.190, 0.081]
BASE_TOP3 = [0.815, 0.574, 0.547, 0.472, 0.376, 0.219]
BASE_ST = [0.151, 0.162, 0.157, 0.161, 0.165, 0.181]
SHRINK_N = 15.0  # 出走数が少ない選手の成績は平均に寄せる
RACER_STATS_PATH = os.path.join(os.path.dirname(__file__), "racer_stats.json")


def course_stat_values(stats, course):
    """選手のコース別成績 [出走, 1着, 2連対, 3連対, ST合計, ST回数] を、全国平均との差(出走数で補正済み)にする。"""
    row = (stats or {}).get(str(course)) or (stats or {}).get(course)
    if not row:
        return 0.0, 0.0, 0.0, 0.0
    n, w, t2, t3, st_sum, st_n = (list(row) + [0] * 6)[:6]
    c = course - 1
    d_win = (w + SHRINK_N * BASE_WIN[c]) / (n + SHRINK_N) - BASE_WIN[c]
    d_top2 = (t2 + SHRINK_N * BASE_TOP2[c]) / (n + SHRINK_N) - BASE_TOP2[c]
    d_top3 = (t3 + SHRINK_N * BASE_TOP3[c]) / (n + SHRINK_N) - BASE_TOP3[c]
    d_st = (st_sum + SHRINK_N * BASE_ST[c]) / (st_n + SHRINK_N) - BASE_ST[c]
    return d_win, d_top2, d_top3, d_st


# ---- 選手の得意・苦手なコース ----
PROFILE_MIN_TOTAL = 20     # 全コース合わせてこれ未満の出走なら判定しない
PROFILE_MIN_COURSE = 10    # そのコースでこれ未満の出走なら「得意・苦手」を付けない
PROFILE_CUT = 0.15         # 着順点の差がこれ以上で得意、これ以下（マイナス）で苦手


def _logit(p):
    return math.log(p / (1.0 - p))


_BASE_LOGITS = [[_logit(base[c]) for base in (BASE_WIN, BASE_TOP2, BASE_TOP3)] for c in range(6)]


def _expected_points(theta, c):
    """力が theta の選手が c コース（0始まり）から走った時に見込まれる着順点（1着3点・2着2点・3着1点）。"""
    return sum(1.0 / (1.0 + math.exp(-(lg + theta))) for lg in _BASE_LOGITS[c])


def course_profile(stats):
    """選手のコース別成績から、コースごとの成績と「得意・苦手」を出す。

    強い選手はどのコースでも平均より上なので、全国平均との差ではなく「その選手自身の力から見込まれる成績」と比べる。
    力（theta）は全コースの着順点の合計に合うように決め、各コースで実際の着順点が見込みよりどれだけ多いかを
    1走あたりにして（出走数が少ないコースは0に寄せて）dev とする。
    戻り値: {コース: {"n", "win", "top2", "top3", "dev", "mark"}}（mark は "得意" / "苦手" / ""）。
    """
    rows = {}
    for c in range(1, 7):
        row = (stats or {}).get(str(c)) or (stats or {}).get(c)
        if row and row[0]:
            n, w, t2, t3 = (list(row) + [0] * 4)[:4]
            rows[c] = (n, w, t2, t3)
    total = sum(r[0] for r in rows.values())
    out = {c: {"n": r[0], "win": r[1] / r[0], "top2": r[2] / r[0], "top3": r[3] / r[0], "dev": 0.0, "mark": ""}
           for c, r in rows.items()}
    if total < PROFILE_MIN_TOTAL:
        return out
    points = sum(r[1] + r[2] + r[3] for r in rows.values())
    lo, hi = -6.0, 6.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if sum(r[0] * _expected_points(mid, c - 1) for c, r in rows.items()) < points:
            lo = mid
        else:
            hi = mid
    theta = (lo + hi) / 2.0
    for c, r in rows.items():
        dev = (r[1] + r[2] + r[3] - r[0] * _expected_points(theta, c - 1)) / (r[0] + SHRINK_N)
        out[c]["dev"] = dev
        if r[0] >= PROFILE_MIN_COURSE:
            out[c]["mark"] = "得意" if dev >= PROFILE_CUT else "苦手" if dev <= -PROFILE_CUT else ""
    return out


def course_check(race, courses):
    """今日のコースが「得意」「苦手」にあたる艇をまとめる。courses は艇番順の進入コース。"""
    good, weak = [], []
    for b, c in zip(sorted(race["boats"], key=lambda x: x["boat"]), courses):
        mark = (course_profile(b.get("course_stats")).get(int(c)) or {}).get("mark")
        if mark == "得意":
            good.append((b["boat"], int(c)))
        elif mark == "苦手":
            weak.append((b["boat"], int(c)))
    parts = []
    if good:
        parts.append("今日のコースが得意: " + " ".join(f"{n}号艇（{c}コース）" for n, c in good))
    if weak:
        parts.append("苦手: " + " ".join(f"{n}号艇（{c}コース）" for n, c in weak))
    return {"good": good, "weak": weak,
            "headline": "　".join(parts) if parts else "今日のコースがはっきり得意・苦手な選手はいません"}


# ---- 選手の癖（habits）----
# コース別の平均着順と、「そのコースから 差し / まくり / まくり差し で勝つ」割合、
# 「1コースで出て 差し / まくり / まくり差し で負ける」割合の全国平均（2025-12〜2026-12 の約5.5万レース）。
BASE_PLACE = [2.03, 3.26, 3.355, 3.627, 3.951, 4.6]
BASE_SASHI = [0.0, 0.0837, 0.0149, 0.0187, 0.004, 0.0021]
BASE_MAKURI = [0.0, 0.0381, 0.053, 0.0496, 0.0126, 0.0059]
BASE_MAKURIZASHI = [0.0, 0.0, 0.0482, 0.0268, 0.038, 0.0084]
BASE_C1_LOSE_SASHI = 0.1215
BASE_C1_LOSE_MAKURI = 0.157 + 0.1196   # まくり + まくり差し
TECH_SASHI, TECH_MAKURI, TECH_MAKURIZASHI = 2, 3, 4   # 決まり手の番号（公式・Open API 共通）


def _shrunk_dev(got, n, base):
    """実績の割合を、出走数が少ないほど全国平均に寄せたうえで、平均との差にする。"""
    return (got + SHRINK_N * base) / (n + SHRINK_N) - base


def habit_win_dev(habits, course, tech):
    """その選手が、このコースから tech（決まり手番号）で勝つ割合の、全国平均との差。"""
    base = {TECH_SASHI: BASE_SASHI, TECH_MAKURI: BASE_MAKURI, TECH_MAKURIZASHI: BASE_MAKURIZASHI}[tech][course - 1]
    row = ((habits or {}).get("kim") or {}).get(str(course))
    if not row:
        return 0.0
    return _shrunk_dev(row[tech], row[0], base)


def habit_c1_lose_dev(habits):
    """その選手が1コースの時に (まくり・まくり差しで負ける割合, 差しで負ける割合) の、全国平均との差。"""
    row = (habits or {}).get("c1lose")
    if not row:
        return 0.0, 0.0
    return (_shrunk_dev(row[TECH_MAKURI] + row[TECH_MAKURIZASHI], row[0], BASE_C1_LOSE_MAKURI),
            _shrunk_dev(row[TECH_SASHI], row[0], BASE_C1_LOSE_SASHI))


def habit_venue_dev(habits, jcd):
    """その場での着順の良さ（コースの平均着順との差。プラスが良い）から、全場での良さを引いたもの。"""
    h = habits or {}
    v = (h.get("vperf") or {}).get(str(jcd))
    if not v:
        return 0.0
    a = h.get("perf") or [0, 0.0]
    overall = a[1] / (a[0] + 10.0)
    return v[1] / (v[0] + 10.0) - overall * v[0] / (v[0] + 10.0)


def habit_st_std(habits):
    """スタートタイミングのばらつき（標準偏差）。出走が少なければ None。"""
    s = (habits or {}).get("stv")
    if not s or s[0] < 5:
        return None
    var = max(s[2] / s[0] - (s[1] / s[0]) ** 2, 0.0)
    return (var ** 0.5 * s[0] + 0.06 * 10) / (s[0] + 10)


def update_habits(habits, course, place, technique, jcd, st=None):
    """1走ぶんの結果で habits を更新する（学習スクリプトが使う）。technique はそのレースの決まり手番号。"""
    kim = habits.setdefault("kim", {}).setdefault(str(course), [0] * 7)
    kim[0] += 1
    if place == 1 and technique and 1 <= technique <= 6:
        kim[technique] += 1
    if course == 1:
        lose = habits.setdefault("c1lose", [0] * 7)
        lose[0] += 1
        if place != 1 and technique and 1 <= technique <= 6:
            lose[technique] += 1
    d = round(BASE_PLACE[course - 1] - place, 3)
    a = habits.setdefault("perf", [0, 0.0])
    a[0] += 1; a[1] = round(a[1] + d, 3)
    v = habits.setdefault("vperf", {}).setdefault(str(jcd), [0, 0.0])
    v[0] += 1; v[1] = round(v[1] + d, 3)
    if st is not None:
        s = habits.setdefault("stv", [0, 0.0, 0.0])
        s[0] += 1; s[1] = round(s[1] + st, 4); s[2] = round(s[2] + st * st, 5)


_racer_stats_cache = {}


def load_racer_stats(path=RACER_STATS_PATH):
    if path not in _racer_stats_cache:
        try:
            with open(path, encoding="utf-8") as f:
                _racer_stats_cache[path] = json.load(f)
        except (OSError, ValueError):
            _racer_stats_cache[path] = {"racers": {}, "meta": {}}
    return _racer_stats_cache[path]


def attach_racer_stats(race, table=None):
    """各艇に course_stats（選手のコース別成績）と habits（選手の癖）を付ける。"""
    table = table or load_racer_stats()
    racers = table.get("racers", {})
    habits = table.get("habits", {})
    for b in race["boats"]:
        if not b.get("course_stats"):
            b["course_stats"] = racers.get(str(b.get("toban")), {})
        if not b.get("habits"):
            b["habits"] = habits.get(str(b.get("toban")), {})
    return race


def _num(v, default=None):
    try:
        if v is None or v == "":
            return default
        f = float(v)
        if math.isnan(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


def _rel(values):
    """レース内平均との差。欠損(None)は平均扱い(=0)。"""
    known = [v for v in values if v is not None]
    if not known:
        return [0.0] * len(values)
    mean = sum(known) / len(known)
    return [0.0 if v is None else v - mean for v in values]


def wind_components(speed, direction):
    """公式サイトの風向番号(1-16, 17=無風)を 追い風 / 向かい風 / 横風 の強さに分解する。

    公式の図はスタンドが下・1マークが右。番号1が上向きで時計回りに22.5度ずつ。
    5 = 右向き = スタートから1マークへ吹く追い風、13 = 向かい風。
    """
    speed = _num(speed, 0.0) or 0.0
    direction = int(_num(direction, 0) or 0)
    if speed <= 0 or not 1 <= direction <= 16:
        return 0.0, 0.0, 0.0
    ang = math.radians((direction - 1) * 22.5)
    along = speed * math.sin(ang)
    cross = speed * math.cos(ang)
    return max(along, 0.0), max(-along, 0.0), abs(cross)


def wind_label(speed, direction):
    speed = _num(speed, 0.0) or 0.0
    direction = int(_num(direction, 0) or 0)
    if speed <= 0 or not 1 <= direction <= 16:
        return "無風"
    tail, head, cross = wind_components(speed, direction)
    along = tail - head
    if abs(along) >= 2.4 * cross:
        return "追い風" if along > 0 else "向かい風"
    if cross >= 2.4 * abs(along):
        return "横風"
    return "斜め追い風" if along > 0 else "斜め向かい風"


def series_score(series):
    """今節成績(着順のリスト)を -1(好調)〜+1(不調) 程度の値にする。出走が少ないほど0に寄せる。"""
    places = []
    for s in series or []:
        p = s.get("place") if isinstance(s, dict) else s
        p = _num(p)
        if p is not None and 1 <= p <= 6:
            places.append(p)
    if not places:
        return 0.0
    n = len(places)
    return (sum(places) / n - 3.5) * n / (n + 2.0) / 2.5


def resolve_courses(race, use_preview=True):
    """進入コース。スタート展示の進入が 1〜6 の並べ替えになっていればそれ、なければ枠なり。"""
    boats = sorted(race["boats"], key=lambda b: b["boat"])
    lanes = [b["boat"] for b in boats]
    pv = race.get("preview") if use_preview else None
    if pv:
        cs = []
        for b in boats:
            c = _num((pv.get("boats") or {}).get(b["boat"], {}).get("course"))
            cs.append(int(c) if c is not None else None)
        if sorted(c for c in cs if c is not None) == list(range(1, len(boats) + 1)) and len(boats) == 6:
            return cs
    return lanes


def has_preview(race):
    pv = race.get("preview")
    if not pv:
        return False
    n = sum(1 for b in (pv.get("boats") or {}).values() if _num(b.get("ex_time")))
    return n >= 4


def build_features(race, use_preview=True):
    """6艇ぶんの特徴量行列 (6, N_FEATURES) と進入コース配列を返す。"""
    boats = sorted(race["boats"], key=lambda b: b["boat"])
    if len(boats) != 6:
        raise ValueError("6艇そろっていないレースは計算できません")
    use_preview = use_preview and has_preview(race)
    courses = resolve_courses(race, use_preview)
    X = np.zeros((6, N_FEATURES), dtype=np.float64)

    nat_win = _rel([_num(b.get("nat_win")) for b in boats])
    loc_raw = []
    for b in boats:
        lw = _num(b.get("loc_win"))
        loc_raw.append(lw if lw else _num(b.get("nat_win")))
    loc_win = _rel(loc_raw)
    nat_2 = _rel([_num(b.get("nat_2")) for b in boats])
    nat_3 = _rel([_num(b.get("nat_3")) for b in boats])
    avg_st = _rel([(_num(b.get("avg_st")) or None) for b in boats])
    motor_2 = _rel([(_num(b.get("motor_2")) or None) for b in boats])
    motor_3 = _rel([(_num(b.get("motor_3")) or None) for b in boats])
    boat_2 = _rel([(_num(b.get("boat_2")) or None) for b in boats])
    weight = _rel([(_num(b.get("weight")) or None) for b in boats])
    loc_2 = _rel([(_num(b.get("loc_2")) or None) for b in boats])
    loc_3 = _rel([(_num(b.get("loc_3")) or None) for b in boats])
    age = _rel([_num(b.get("age")) for b in boats])
    jcd = race.get("jcd")
    by_course = {courses[i]: boats[i] for i in range(6)}
    in_lose_mk, in_lose_ss = habit_c1_lose_dev(by_course[1].get("habits")) if 1 in by_course else (0.0, 0.0)
    hb_venue = _rel([habit_venue_dev(b.get("habits"), jcd) for b in boats])
    hb_st_std = _rel([habit_st_std(b.get("habits")) for b in boats])
    mh = [b.get("motor_hist") or {} for b in boats]
    m_perf = _rel([h.get("perf", 0.0) for h in mh])
    m_exd = _rel([h.get("exd", 0.0) for h in mh])
    m_exd_fast = _rel([h.get("exd_fast", 0.0) for h in mh])
    m_pair = _rel([h.get("pair", 0.0) for h in mh])

    for i, b in enumerate(boats):
        c = courses[i]
        X[i, c - 1] = 1.0
        hb = b.get("habits")
        X[i, _IDX["loc_2"]] = loc_2[i] / 10.0
        X[i, _IDX["loc_3"]] = loc_3[i] / 10.0
        if c >= 2:
            X[i, _IDX["hb_makuri"]] = habit_win_dev(hb, c, TECH_MAKURI) * 10.0
            X[i, _IDX["hb_sashi"]] = habit_win_dev(hb, c, TECH_SASHI) * 10.0
            X[i, _IDX["hb_makurizashi"]] = habit_win_dev(hb, c, TECH_MAKURIZASHI) * 10.0
            X[i, _IDX[f"course{c}_x_in_lose_makuri"]] = in_lose_mk * 10.0
            X[i, _IDX[f"course{c}_x_in_lose_sashi"]] = in_lose_ss * 10.0
        else:
            X[i, _IDX["c1_threat_makuri"]] = sum(
                habit_win_dev(by_course[k].get("habits"), k, TECH_MAKURI)
                + habit_win_dev(by_course[k].get("habits"), k, TECH_MAKURIZASHI) for k in range(2, 7) if k in by_course) * 10.0
            X[i, _IDX["c1_threat_sashi"]] = sum(
                habit_win_dev(by_course[k].get("habits"), k, TECH_SASHI) for k in range(2, 5) if k in by_course) * 10.0
            X[i, _IDX["c1_lose_makuri"]] = in_lose_mk * 10.0
            X[i, _IDX["c1_lose_sashi"]] = in_lose_ss * 10.0
        X[i, _IDX["hb_venue"]] = hb_venue[i]
        X[i, _IDX["hb_st_std"]] = hb_st_std[i] * 10.0
        X[i, _IDX["l_count"]] = min(_num(b.get("l"), 0.0) or 0.0, 2.0)
        X[i, _IDX["age"]] = age[i] / 10.0
        X[i, _IDX["m_perf"]] = m_perf[i]
        X[i, _IDX["m_exd"]] = m_exd[i] * 10.0
        X[i, _IDX["m_exd_fast"]] = m_exd_fast[i] * 10.0
        X[i, _IDX["m_pair"]] = m_pair[i] * 10.0
        X[i, _IDX["nat_win"]] = nat_win[i]
        X[i, _IDX["loc_win"]] = loc_win[i]
        X[i, _IDX["nat_2"]] = nat_2[i] / 10.0
        X[i, _IDX["nat_3"]] = nat_3[i] / 10.0
        cls = str(b.get("cls") or "").upper()
        if cls in CLASSES:
            X[i, _IDX[f"class_{cls}"]] = 1.0
        X[i, _IDX["avg_st"]] = avg_st[i] * 10.0
        X[i, _IDX["f_count"]] = min(_num(b.get("f"), 0.0) or 0.0, 2.0)
        X[i, _IDX["motor_2"]] = motor_2[i] / 10.0
        X[i, _IDX["motor_3"]] = motor_3[i] / 10.0
        X[i, _IDX["boat_2"]] = boat_2[i] / 10.0
        X[i, _IDX["weight"]] = weight[i] / 5.0
        X[i, _IDX[f"course{c}_x_nat_win"]] = nat_win[i]
        X[i, _IDX["series_place"]] = series_score(b.get("series"))
        if c < b["boat"]:
            X[i, _IDX["moved_in"]] = 1.0
        elif c > b["boat"]:
            X[i, _IDX["moved_out"]] = 1.0
        d_win, d_top2, d_top3, d_st = course_stat_values(b.get("course_stats"), c)
        X[i, _IDX["crs_win"]] = d_win * 10.0
        X[i, _IDX["crs_top2"]] = d_top2 * 10.0
        X[i, _IDX["crs_top3"]] = d_top3 * 10.0
        X[i, _IDX["crs_st"]] = d_st * 10.0
        if c == 1:
            X[i, _IDX["course1_x_crs_win"]] = d_win * 10.0

    if not use_preview:
        return X, courses

    pv = race["preview"]
    pb = pv.get("boats") or {}
    ex_raw = [(_num(pb.get(b["boat"], {}).get("ex_time")) or None) for b in boats]
    ex_time = _rel(ex_raw)
    st_raw = [_num(pb.get(b["boat"], {}).get("st")) for b in boats]
    st_clip = [None if s is None else max(min(s, 0.40), -0.05) for s in st_raw]
    ex_st = _rel(st_clip)
    tail, head, cross = wind_components(pv.get("wind"), pv.get("wind_dir"))
    wave = min(_num(pv.get("wave"), 0.0) or 0.0, 20.0)
    st_by_course = {courses[i]: st_clip[i] for i in range(6)}
    known_ex = [v for v in ex_raw if v is not None]
    best_ex = min(known_ex) if known_ex else None

    for i, b in enumerate(boats):
        c = courses[i]
        p = pb.get(b["boat"], {})
        X[i, _IDX[f"course{c}_x_ex_time"]] = max(min(ex_time[i], 0.3), -0.3) * 10.0
        X[i, _IDX["ex_st"]] = ex_st[i] * 10.0
        if st_raw[i] is not None and st_raw[i] < 0:
            X[i, _IDX["ex_st_flying"]] = 1.0
        X[i, _IDX["tilt"]] = _num(p.get("tilt"), 0.0) or 0.0
        X[i, _IDX["weight_adj"]] = _num(p.get("weight_adj"), 0.0) or 0.0
        X[i, _IDX[f"course{c}_x_tailwind"]] = tail / 5.0
        X[i, _IDX[f"course{c}_x_headwind"]] = head / 5.0
        X[i, _IDX[f"course{c}_x_crosswind"]] = cross / 5.0
        X[i, _IDX[f"course{c}_x_wave"]] = wave / 5.0
        if c >= 2 and st_clip[i] is not None and st_by_course.get(c - 1) is not None:
            X[i, _IDX["st_vs_inner"]] = (st_by_course[c - 1] - st_clip[i]) * 10.0
        if best_ex is not None and ex_raw[i] is not None and ex_raw[i] <= best_ex + 1e-9:
            X[i, _IDX["ex_time_rank1"]] = 1.0
    return X, courses


# ---------------------------------------------------------------------------
# 推論
# ---------------------------------------------------------------------------
_weights_cache = {}


def load_weights(path=WEIGHTS_PATH):
    if path not in _weights_cache:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        models = {}
        for name in ("pre", "live"):
            m = raw["models"][name]
            models[name] = {k: np.asarray(v, dtype=np.float64) for k, v in m.items()}
        _weights_cache[path] = {"models": models, "meta": raw.get("meta", {})}
    return _weights_cache[path]


def _softmax(u, mask):
    u = np.where(mask, u, -np.inf)
    u = u - np.max(u)
    e = np.where(mask, np.exp(u), 0.0)
    return e / e.sum()


def trifecta_probs(X, courses, jcd, w):
    """3連単120通りの確率 P[i,j,k]（i,j,k は艇番-1）を返す。"""
    v = int(jcd) - 1
    ci = np.asarray(courses) - 1
    u1 = X @ w["w1"] + w["v1"][v, ci]
    u2 = X @ w["w2"] + w["v2"][v, ci]
    u3 = X @ w["w3"] + w["v3"][v, ci]
    allm = np.ones(6, dtype=bool)
    p1 = _softmax(u1, allm)
    P = np.zeros((6, 6, 6))
    for i in range(6):
        m2 = allm.copy()
        m2[i] = False
        p2 = _softmax(u2 + w["p12"][ci[i], ci], m2)
        for j in range(6):
            if j == i:
                continue
            m3 = m2.copy()
            m3[j] = False
            p3 = _softmax(u3 + w["p13"][ci[i], ci] + w["p23"][ci[j], ci], m3)
            P[i, j, :] = p1[i] * p2[j] * p3
    return P


def predict(race, use_preview=True, weights=None):
    """レース辞書から予想結果を作る。

    戻り値:
      mode      : "live"(展示込み) / "pre"(出走表のみ)
      courses   : 予想に使った進入コース（艇番順）
      P         : 3連単確率 6x6x6
      win       : 各艇の1着確率、top2 / top3 : 2連対・3連対確率
      trifecta  : [(確率, (1着,2着,3着)), ...] 確率の高い順
    """
    weights = weights or load_weights()
    live = use_preview and has_preview(race)
    X, courses = build_features(race, use_preview=live)
    w = weights["models"]["live" if live else "pre"]
    P = trifecta_probs(X, courses, race["jcd"], w)
    out = {"mode": "live" if live else "pre", "courses": courses, "market": False}
    out.update(summarize(P))
    return out


def summarize(P) -> dict:
    """3連単確率 P(6x6x6) から、各艇の着順確率と、確率順の買い目一覧を作る。"""
    P = np.asarray(P, dtype=np.float64)
    win = P.sum(axis=(1, 2))
    second = P.sum(axis=(0, 2))
    third = P.sum(axis=(0, 1))
    combos = [
        (float(P[i, j, k]), (i + 1, j + 1, k + 1))
        for i, j, k in itertools.permutations(range(6), 3)
    ]
    combos.sort(reverse=True)
    return {
        "P": P,
        "win": [float(x) for x in win],
        "second": [float(x) for x in second],
        "third": [float(x) for x in third],
        "top2": [float(x) for x in win + second],
        "top3": [float(x) for x in win + second + third],
        "trifecta": combos,
    }


# ---------------------------------------------------------------------------
# オッズ（世間の評価）を予想に取り込む
# ---------------------------------------------------------------------------
# 確定オッズつき1,380レース（モデルは学習外）の検証では、的中組合せの予測はオッズのほうがこのモデルより
# 正確だった。そこで Benter (1994) の「二段目のモデル」と同じく、
#     合成確率 ∝ (モデルの確率)^a × (オッズの確率)^b
# の a, b を、学習外のレースの確定オッズと着順から最尤で決める（scripts/fit_market_blend.py）。
# 決めた値は market_blend.json にあり、無ければ半々（a = b = 0.5）にする。展示後だけ使う。
MARKET_WEIGHT = 0.5
MARKET_BLEND_PATH = os.path.join(os.path.dirname(__file__), "market_blend.json")


def load_market_blend(path=MARKET_BLEND_PATH) -> dict:
    """モデルとオッズの混ぜ方 {"a": モデルの指数, "b": オッズの指数, "meta": 検証結果}。"""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        a, b = float(d["a"]), float(d["b"])
        if a >= 0 and b > 0:
            return {"a": a, "b": b, "meta": d.get("meta", {})}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {"a": 1 - MARKET_WEIGHT, "b": MARKET_WEIGHT, "meta": {}}


def market_probs(odds) -> np.ndarray | None:
    """3連単オッズ120通りから、世間が見ている確率（1/オッズ を合計1にしたもの）を作る。そろっていなければ None。"""
    Q = np.zeros((6, 6, 6))
    for i, j, k in itertools.permutations(range(6), 3):
        o = (odds or {}).get(f"{i + 1}-{j + 1}-{k + 1}")
        if not o or o <= 0:
            return None
        Q[i, j, k] = 1.0 / o
    return Q / Q.sum()


def blend_with_market(P, odds, weight: float | None = None, blend: dict | None = None) -> np.ndarray | None:
    """モデルの確率 P とオッズを混ぜた確率。オッズがそろっていなければ None。

    weight を渡すと 指数を (1 - weight, weight) にする（0 = モデルだけ → None、1 = オッズだけ）。
    渡さなければ market_blend.json の a, b を使う。
    """
    Q = market_probs(odds)
    if weight is not None:
        if weight <= 0:
            return None
        a, b = 1 - weight, weight
    else:
        bl = blend or load_market_blend()
        a, b = bl["a"], bl["b"]
    if Q is None or b <= 0:
        return None
    logB = a * np.log(np.maximum(np.asarray(P, dtype=np.float64), 1e-9)) + b * np.log(np.maximum(Q, 1e-12))
    logB = np.where(Q > 0, logB, -np.inf)
    B = np.exp(logB - logB.max())
    return B / B.sum()
