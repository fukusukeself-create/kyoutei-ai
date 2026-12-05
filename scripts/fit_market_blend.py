"""モデルの確率とオッズ（世間の評価）の混ぜ方を、過去レースの確定オッズから決め直すスクリプト。

Benter (1994) の「二段目のモデル」と同じ考え方で、

    合成確率 ∝ (モデルの確率)^a × (オッズから出した確率)^b

の a, b を、学習外のレースで実際に来た3連単の対数尤度が最大になるように決める。
a が大きいほどモデルが、b が大きいほどオッズが当てになる、という意味になる。
結果は kyotei/market_blend.json に保存され、アプリが展示後の予想で使う。

使い方（リポジトリ直下で）:
    pip install scipy
    python scripts/fit_market_blend.py --start 2026-11-26 --end 2026-12-04

注意:
  - モデルの学習期間（model_weights.json の trained_until）より後の日だけを使うこと（学習外）。
  - 確定オッズは公式サイトから1レース1ページずつ取るので時間がかかる（取ったものは .cache/odds に残る）。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import datetime
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kyotei import model, motors, openapi, service, sources  # noqa: E402
from train_model import download_day  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
VALID = np.zeros((6, 6, 6))
for _i in range(6):
    for _j in range(6):
        for _k in range(6):
            if len({_i, _j, _k}) == 3:
                VALID[_i, _j, _k] = 1.0


def collect_odds(cache, days, workers=6):
    """日ごとの全レースの確定3連単オッズを .cache/odds に保存する（あるものは取り直さない）。"""
    os.makedirs(cache, exist_ok=True)
    jobs = []
    for d in days:
        hd = d.strftime("%Y%m%d")
        try:
            sched = service.get_schedule(hd)
        except Exception:
            continue
        for v in sched["venues"]:
            if not v.get("cancelled"):
                jobs += [(hd, v["jcd"], r) for r in range(1, 13)]

    def get(job):
        hd, jcd, rno = job
        fn = os.path.join(cache, f"{hd}_{jcd:02d}_{rno:02d}.json")
        if os.path.exists(fn):
            return
        for _ in range(3):
            try:
                odds = sources.fetch_odds3t(jcd, rno, hd)
                if odds:
                    with open(fn, "w", encoding="utf-8") as f:
                        json.dump(odds, f)
                return
            except Exception:
                time.sleep(5)

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(get, jobs))


def build(history_files, odds_cache, start):
    """学習外のレースごとに、モデルの確率 P・オッズ A・着順 Y をそろえる。"""
    weights = model.load_weights()
    stats = model.load_racer_stats()
    series_hist = {}
    book = copy.deepcopy(motors.load_book())   # モーターの近況。学習時の帳面に、学習外の日を1日ずつ足していく
    P, A, Y, D = [], [], [], []
    for fn in sorted(history_files):
        with open(fn, encoding="utf-8") as f:
            day = json.load(f)
        day_ord = motors.ordinal(os.path.basename(fn)[:8])
        previews = {openapi.race_key(r): r for r in day["previews"]}
        results = {openapi.race_key(r): r for r in day["results"]}
        for rec in sorted(day["programs"], key=lambda r: (r["race_stadium_number"], r["race_number"])):
            key = openapi.race_key(rec)
            res = results.get(key)
            if res is None:
                continue
            dord = datetime.date(int(key[0][:4]), int(key[0][4:6]), int(key[0][6:])).toordinal()
            ofn = os.path.join(odds_cache, f"{key[0]}_{key[1]:02d}_{key[2]:02d}.json")
            race = openapi.program_to_race(rec)
            if key[0] >= start and len(race["boats"]) == 6 and os.path.exists(ofn):
                for b in race["boats"]:
                    h = series_hist.get((race["jcd"], b["toban"]), [])
                    b["series"] = [{"place": p} for (do, p) in h if dord - do <= 6]
                model.attach_racer_stats(race, stats)
                motors.attach(race, book, day_ord)
                pv = previews.get(key)
                race["preview"] = openapi.preview_to_dict(pv) if pv else None
                r = openapi.result_to_dict(res)
                with open(ofn, encoding="utf-8") as f:
                    odds = json.load(f)
                Q = model.market_probs(odds)
                if r["top3"] and len(r["top3"]) == 3 and Q is not None and model.has_preview(race):
                    a = np.zeros((6, 6, 6))
                    for k, v in odds.items():
                        x, y, z = (int(t) for t in k.split("-"))
                        a[x - 1, y - 1, z - 1] = v
                    P.append(model.predict(race, weights=weights)["P"])
                    A.append(a)
                    Y.append([b - 1 for b in r["top3"]])
                    D.append(key[0])
            for b in res.get("boats") or []:
                p = b.get("racer_place_number")
                if p and 1 <= p <= 6 and b.get("racer_number"):
                    series_hist.setdefault((int(rec["race_stadium_number"]), b["racer_number"]), []).append((dord, p))
        motors.update_day(book, day["programs"], day["previews"], day["results"], day_ord)
    return np.array(P), np.array(A), np.array(Y), np.array(D)


def market_from_odds(A):
    Q = np.where(A > 0, 1.0 / np.where(A > 0, A, 1.0), 0.0) * VALID
    return Q / Q.sum(axis=(1, 2, 3), keepdims=True)


def combine(P, Q, a, b):
    U = a * np.log(np.maximum(P, 1e-9)) + b * np.log(np.maximum(Q, 1e-12))
    U = np.where(VALID > 0, U, -1e30)
    U = U - U.reshape(len(U), -1).max(axis=1)[:, None, None, None]
    E = np.exp(U) * VALID
    return E / E.sum(axis=(1, 2, 3), keepdims=True)


def nll(theta, P, Q, Y):
    C = combine(P, Q, *theta)
    return -np.log(C[np.arange(len(Y)), Y[:, 0], Y[:, 1], Y[:, 2]] + 1e-300).mean()


def fit(P, Q, Y):
    from scipy.optimize import minimize
    return minimize(nll, [0.5, 0.5], args=(P, Q, Y), method="Nelder-Mead").x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="学習外の最初の日 YYYY-MM-DD")
    ap.add_argument("--end", required=True)
    ap.add_argument("--history", default=os.path.join(ROOT, ".cache", "history"))
    ap.add_argument("--odds", default=os.path.join(ROOT, ".cache", "odds"))
    ap.add_argument("--out", default=model.MARKET_BLEND_PATH)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    start = datetime.date.fromisoformat(args.start)
    end = datetime.date.fromisoformat(args.end)
    trained_until = model.load_weights().get("meta", {}).get("trained_until", "")
    if trained_until and args.start <= trained_until:
        sys.exit(f"--start はモデルの学習期間（{trained_until} まで）より後にしてください（学習外で決めるため）")
    days = [start + datetime.timedelta(days=i) for i in range((end - start).days + 1)]
    # 今節成績を作るため、開始の7日前から出走表を読む
    hist_days = [start - datetime.timedelta(days=i) for i in range(7, 0, -1)] + days
    if not args.no_download:
        os.makedirs(args.history, exist_ok=True)
        for d in hist_days:
            download_day(args.history, d)
        collect_odds(args.odds, days)
    files = [os.path.join(args.history, d.strftime("%Y%m%d") + ".json") for d in hist_days]
    P, A, Y, D = build([f for f in files if os.path.exists(f)], args.odds, start.strftime("%Y%m%d"))
    if len(Y) < 300:
        sys.exit(f"レースが少なすぎます（{len(Y)}）。期間を延ばしてください。")
    Q = market_from_odds(A)

    a, b = fit(P, Q, Y)
    # 日ごとに抜いて当てはめ直し、学習外での当てはまりを確かめる
    cv = []
    for d in sorted(set(D)):
        tr, te = D != d, D == d
        cv.append(nll(fit(P[tr], Q[tr], Y[tr]), P[te], Q[te], Y[te]) * te.sum())
    report = {
        "races": int(len(Y)), "days": f"{args.start}..{args.end}",
        "logloss_model": round(float(nll([1, 0], P, Q, Y)), 4),
        "logloss_market": round(float(nll([0, 1], P, Q, Y)), 4),
        "logloss_half": round(float(nll([0.5, 0.5], P, Q, Y)), 4),
        "logloss_fitted_cv": round(float(sum(cv) / len(Y)), 4),
    }
    out = {"a": round(float(a), 4), "b": round(float(b), 4), "meta": report}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))
    print(f"保存しました: {args.out}")


if __name__ == "__main__":
    main()
