"""AI（Claude）の最終予想が、データ予想より回収率を上げるかを過去レースで確かめるスクリプト。

学習外の日の出走表・展示・結果（Boatrace Open API）と、公式サイトの確定3連単オッズ（.cache/odds）を使い、
同じレースについて
  - データ予想（統計AI＋オッズ取り込み＋トリガミ回避）の買い目
  - AI（Claude）の最終の買い目
を1点100円で買ったとして、的中率・回収率・損益を比べる。AIの「見送り」判定どおりに買わなかった場合も出す。

使い方（リポジトリ直下。環境変数 ANTHROPIC_API_KEY が必要。料金がかかる:
Opus 5.5 は1レース約0.1ドル、Fable 5.2 は約0.2ドル）:
    python scripts/backtest_ai.py --races 200                          # Opus 5.5（既定）
    python scripts/backtest_ai.py --races 200 --model claude-fable-5-2  # Fable 5.2
    python scripts/backtest_ai.py --report                             # 両モデルの集計と、同じレースでの比べ合い

  - 結果はモデルごとに .cache/ai_backtest-<モデル>.jsonl に1レース1行で追記される。
    途中で止めても、もう一度同じコマンドで続きから回る。レースの選び方は固定なので、両モデルが同じレースを予想する。
  - --report だけ付けると、API を呼ばずに集計だけ出す。
  - オッズは確定オッズを渡すので、締切前のオッズで判断する実際の利用より、両方とも少し有利な条件になる。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import datetime
import gzip
import json
import os
import random
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kyotei import ai, formation, model, motors, openapi, service  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT_DIR = os.path.join(ROOT, ".cache")


def out_path(model_id: str, out_dir: str = OUT_DIR) -> str:
    return os.path.join(out_dir, f"ai_backtest-{model_id}.jsonl")


def load_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [r for r in (json.loads(line) for line in f if line.strip()) if r.get("ai")]


def load_races(history, odds_cache, start, end):
    """学習外の日の、展示とオッズがそろったレース（レース辞書・オッズ・着順）を日付順に返す。"""
    stats = model.load_racer_stats()
    s = datetime.date.fromisoformat(start)
    e = datetime.date.fromisoformat(end)
    days = [s - datetime.timedelta(days=i) for i in range(7, 0, -1)]
    days += [s + datetime.timedelta(days=i) for i in range((e - s).days + 1)]
    series_hist, out = {}, []
    book = copy.deepcopy(motors.load_book())   # モーターの近況。学習時の帳面に、学習外の日を1日ずつ足していく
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
                motors.attach(race, book, d.toordinal())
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
        motors.update_day(book, day["programs"], day["previews"], day["results"], d.toordinal())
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


def report_one(rows, name):
    print(f"\n=== {name}: AIの予想が取れたレース {len(rows)} ===")
    cost = sum((r.get("usage") or {}).get("cost_usd", 0) for r in rows)
    print(f"API料金の合計（目安）: {cost:.2f} ドル")
    summarize(rows, "data", "データ予想（いまの既定）")
    summarize(rows, "ai", f"AI（{name}）の買い目")
    summarize(rows, "ai", "AI の買い目（見送り以外）", only=lambda r: r.get("verdict") != "見送り")
    summarize(rows, "ai", "AI の買い目（勝負だけ）", only=lambda r: r.get("verdict") == "勝負")
    summarize(rows, "data", "データ予想（AIが見送り以外）", only=lambda r: r.get("verdict") != "見送り")
    same = sum(set(r["ai"]) == set(r["data"]) for r in rows)
    print(f"AI とデータ予想の買い目が全く同じだったレース: {same}/{len(rows)}")


def report(out_dir=OUT_DIR):
    found = {m: load_rows(out_path(m, out_dir)) for m in ai.CLAUDE_MODELS}
    found = {m: rows for m, rows in found.items() if rows}
    if not found:
        print("まだ結果がありません。")
        return
    for m, rows in found.items():
        report_one(rows, ai.model_label(m))
    if len(found) >= 2:
        ids = set.intersection(*({r["id"] for r in rows} for rows in found.values()))
        print(f"\n=== 同じ {len(ids)} レースでの比べ合い ===")
        if not ids:
            return
        first = next(iter(found.values()))
        summarize([r for r in first if r["id"] in ids], "data", "データ予想（いまの既定）")
        for m, rows in found.items():
            summarize([r for r in rows if r["id"] in ids], "ai", f"AI（{ai.model_label(m)}）")


def select_races(args):
    """予想させるレースを決まった順で選ぶ。--pack があれば、そこに保存したレースをそのまま使う。"""
    if args.pack:
        with gzip.open(args.pack, "rt", encoding="utf-8") as f:
            races = json.load(f)
        for r in races:
            pv = r["race"].get("preview")
            if pv and pv.get("boats"):      # JSON にすると艇番のキーが文字になるので数に戻す
                pv["boats"] = {int(k): v for k, v in pv["boats"].items()}
        return races[:args.races]
    races = load_races(args.history, args.odds, args.start, args.end)
    random.Random(20261205).shuffle(races)
    return races[:args.races]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-11-26")
    ap.add_argument("--end", default="2026-12-04")
    ap.add_argument("--races", type=int, default=200)
    ap.add_argument("--style", default=formation.DEFAULT_STYLE)
    ap.add_argument("--history", default=os.path.join(ROOT, ".cache", "history"))
    ap.add_argument("--odds", default=os.path.join(ROOT, ".cache", "odds"))
    ap.add_argument("--model", default="claude-opus-5-5", choices=list(ai.CLAUDE_MODELS),
                    help="予想させる Claude のモデル（claude-opus-5-5 / claude-fable-5-2）")
    ap.add_argument("--report", action="store_true", help="APIを呼ばずに集計だけ出す")
    ap.add_argument("--pack", default="", help="レース資料をまとめたファイル（--export-pack で作る）から読む。過去データの取得が要らない")
    ap.add_argument("--export-pack", default="", help="選んだレースの資料・オッズ・結果を1つのファイルに保存して終わる（APIは呼ばない）")
    ap.add_argument("--out-dir", default=OUT_DIR, help="結果（1レース1行の .jsonl）を置く場所")
    ap.add_argument("--workers", type=int, default=1, help="同時に予想させる数")
    args = ap.parse_args()
    if args.report:
        report(args.out_dir)
        return
    if args.export_pack:
        races = select_races(args)
        os.makedirs(os.path.dirname(os.path.abspath(args.export_pack)), exist_ok=True)
        with gzip.open(args.export_pack, "wt", encoding="utf-8") as f:
            json.dump(races, f, ensure_ascii=False, separators=(",", ":"))
        print(f"保存しました: {args.export_pack}（{len(races)} レース）")
        return
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        sys.exit("環境変数 ANTHROPIC_API_KEY がありません。")
    # 実行環境が別の宛先を ANTHROPIC_BASE_URL に入れていても、Anthropic API に直接つなぐ
    os.environ.pop("ANTHROPIC_BASE_URL", None)

    races = select_races(args)
    os.makedirs(args.out_dir, exist_ok=True)
    out = out_path(args.model, args.out_dir)
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = [r for r in races if r["id"] not in done]
    print(f"モデル {ai.model_label(args.model)} / 対象 {len(races)} レース（済み {len(races) - len(todo)}）", flush=True)
    lock = threading.Lock()
    stop = threading.Event()
    count = [0]

    def one(r):
        if stop.is_set():
            return
        analysis = service.analyze(r["race"], args.style, r["odds"], True)
        row = {"id": r["id"], "top3": r["top3"], "odds": r["odds"], "data": tickets_of(analysis["cards"])}
        try:
            res = ai.predict_with_ai("claude", key, r["race"], analysis, args.style, odds=r["odds"],
                                    model_name=args.model)
            row.update(ai=ai_tickets(res), verdict=res.get("verdict"), usage=res.get("usage"))
        except ai.AIError as e:
            row.update(ai=None, error=str(e))
            print(f"  {r['id']}: {e}", flush=True)
            if "APIキー" in str(e) or "残高" in str(e):
                stop.set()      # キーの誤り・残高不足は、残りを回しても同じなので止める
                return
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count[0] += 1
            if count[0] % 10 == 0:
                print(f"{count[0]}/{len(todo)}", flush=True)

    with cf.ThreadPoolExecutor(max(1, args.workers)) as ex:
        list(ex.map(one, todo))
    report(args.out_dir)


if __name__ == "__main__":
    main()
