"""AI（Claude）の最終予想が、データ予想より回収率を上げるかを過去レースで確かめるスクリプト。

学習外の日の出走表・展示・結果（Boatrace Open API）と、公式サイトの確定3連単オッズ（.cache/odds）を使い、
同じレースについて
  - データ予想（統計AI＋オッズ取り込み＋トリガミ回避）の買い目
  - AI（Claude）の最終の買い目
を1点100円で買ったとして、的中率・回収率・損益を比べる。AIの「見送り」判定どおりに買わなかった場合も出す。

使い方（リポジトリ直下。環境変数 ANTHROPIC_API_KEY が必要。料金がかかる: 1レース約0.1ドル）:
    python scripts/backtest_ai.py --start 2026-11-26 --end 2026-12-04 --races 200

  - 結果は .cache/ai_backtest.jsonl に1レース1行で追記される。途中で止めても、もう一度同じコマンドで続きから回る。
  - --report だけ付けると、API を呼ばずに集計だけ出す。
  - オッズは確定オッズを渡すので、締切前のオッズで判断する実際の利用より、両方とも少し有利な条件になる。
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kyotei import ai, formation, model, openapi, service  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, ".cache", "ai_backtest.jsonl")


def load_races(history, odds_cache, start, end):
    """学習外の日の、展示とオッズがそろったレース（レース辞書・オッズ・着順）を日付順に返す。"""
    stats = model.load_racer_stats()
    s = datetime.date.fromisoformat(start)
    e = datetime.date.fromisoformat(end)
    days = [s - datetime.timedelta(days=i) for i in range(7, 0, -1)]
    days += [s + datetime.timedelta(days=i) for i in range((e - s).days + 1)]
    series_hist, out = {}, []
    for d in days:
        fn = os.path.join(history, d.strftime("%Y%m%d") + ".json")
        if not os.path.exists(fn):
            continue
        with open(fn, encoding="utf-8") as f:
            day = json.load(f)
        previews = {openapi.race_key(r): r for r in day["previews"]}
        results = {openapi.race_key(r): r for r in day["results"]}
        for rec in sorted(day["programs"], key=lambda r: (r["race_stadium_number"], r["race_number"])):
            key = openapi.race_key(rec)
            res = results.get(key)
            if res is None:
                continue
            dord = d.toordinal()
            race = openapi.program_to_race(rec)
            ofn = os.path.join(odds_cache, f"{key[0]}_{key[1]:02d}_{key[2]:02d}.json")
            if d >= s and len(race["boats"]) == 6 and os.path.exists(ofn):
                for b in race["boats"]:
                    h = series_hist.get((race["jcd"], b["toban"]), [])
                    b["series"] = [{"place": p} for (do, p) in h if dord - do <= 6]
                model.attach_racer_stats(race, stats)
                pv = previews.get(key)
                race["preview"] = openapi.preview_to_dict(pv) if pv else None
                r = openapi.result_to_dict(res)
                with open(ofn, encoding="utf-8") as f:
                    odds = json.load(f)
                if r["top3"] and len(r["top3"]) == 3 and formation.has_all_odds(odds) and model.has_preview(race):
                    out.append({"id": f"{key[0]}_{key[1]:02d}_{key[2]:02d}", "race": race, "odds": odds,
                                "top3": "-".join(str(x) for x in r["top3"])})
            for b in res.get("boats") or []:
                p = b.get("racer_place_number")
                if p and 1 <= p <= 6 and b.get("racer_number"):
                    series_hist.setdefault((int(rec["race_stadium_number"]), b["racer_number"]), []).append((dord, p))
    return out


def tickets_of(cards):
    return [t["ticket"] for c in cards for t in c["tickets"]]


def ai_tickets(res):
    tk = formation.expand(res["main"])
    if res.get("sub"):
        tk += [t for t in formation.expand(res["sub"]) if t not in set(tk)]
    return [f"{a}-{b}-{c}" for a, b, c in tk]


def summarize(rows, key, label, only=None):
    st = rt = hits = n = 0
    per = []
    for r in rows:
        if only and not only(r):
            continue
        tk = r[key]
        if not tk:
            continue
        n += 1
        stake = 100 * len(tk)
        ret = r["odds"][r["top3"]] * 100 if r["top3"] in tk else 0.0
        hits += ret > 0
        st += stake; rt += ret
        per.append((stake, ret))
    if not n:
        print(f"{label:34s} 対象なし")
        return
    rng = np.random.default_rng(0)
    a = np.array(per)
    idx = rng.integers(0, len(a), (2000, len(a)))
    boot = a[idx, 1].sum(1) / a[idx, 0].sum(1)
    lo, hi = np.percentile(boot, [5, 95])
    print(f"{label:34s} 買ったR {n:4d} 平均{st / 100 / n:5.1f}点 的中率 {hits / n:6.1%} "
          f"回収率 {rt / st:6.1%} 90%区間[{lo:.2f},{hi:.2f}] 損益 {rt - st:+,.0f}円")


def report(path=OUT):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = [r for r in rows if r.get("ai")]
    print(f"AIの予想が取れたレース: {len(rows)}")
    cost = sum((r.get("usage") or {}).get("cost_usd", 0) for r in rows)
    print(f"API料金の合計（目安）: {cost:.2f} ドル")
    summarize(rows, "data", "データ予想（いまの既定）")
    summarize(rows, "ai", "AI（Claude）の買い目")
    summarize(rows, "ai", "AI の買い目（見送り以外）", only=lambda r: r.get("verdict") != "見送り")
    summarize(rows, "ai", "AI の買い目（勝負だけ）", only=lambda r: r.get("verdict") == "勝負")
    summarize(rows, "data", "データ予想（AIが見送り以外）", only=lambda r: r.get("verdict") != "見送り")
    same = sum(set(r["ai"]) == set(r["data"]) for r in rows)
    print(f"AI とデータ予想の買い目が全く同じだったレース: {same}/{len(rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-11-26")
    ap.add_argument("--end", default="2026-12-04")
    ap.add_argument("--races", type=int, default=200)
    ap.add_argument("--style", default=formation.DEFAULT_STYLE)
    ap.add_argument("--history", default=os.path.join(ROOT, ".cache", "history"))
    ap.add_argument("--odds", default=os.path.join(ROOT, ".cache", "odds"))
    ap.add_argument("--report", action="store_true", help="APIを呼ばずに集計だけ出す")
    args = ap.parse_args()
    if args.report:
        report()
        return
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        sys.exit("環境変数 ANTHROPIC_API_KEY がありません。")
    # 実行環境が別の宛先を ANTHROPIC_BASE_URL に入れていても、Anthropic API に直接つなぐ
    os.environ.pop("ANTHROPIC_BASE_URL", None)

    races = load_races(args.history, args.odds, args.start, args.end)
    random.Random(20261205).shuffle(races)
    races = races[:args.races]
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    print(f"対象 {len(races)} レース（済み {len(done & {r['id'] for r in races})}）")
    for i, r in enumerate(races, 1):
        if r["id"] in done:
            continue
        analysis = service.analyze(r["race"], args.style, r["odds"], True)
        row = {"id": r["id"], "top3": r["top3"], "odds": r["odds"], "data": tickets_of(analysis["cards"])}
        try:
            res = ai.predict_with_ai("claude", key, r["race"], analysis, args.style, odds=r["odds"])
            row.update(ai=ai_tickets(res), verdict=res.get("verdict"), usage=res.get("usage"))
        except ai.AIError as e:
            row.update(ai=None, error=str(e))
            print(f"  {r['id']}: {e}")
            if "APIキー" in str(e) or "残高" in str(e):
                break
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if i % 10 == 0:
            print(f"{i}/{len(races)}", flush=True)
    report()


if __name__ == "__main__":
    main()
