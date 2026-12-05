"""モーターの近況（機力チェック）のテスト。通信はしない。"""
import copy

from kyotei import ai, model, motors, service
from tests.test_core import make_race


def make_day(dord, motor_place, ex_fast=None, motor_2=35.0, jcd=12, races=3):
    """Open API の形の1日ぶん。motor_place: {艇番: 着順}。艇番 n はモーター 10+n、選手 4000+n、コース n。"""
    hd = motors.hd_of(dord)
    date = f"{hd[:4]}-{hd[4:6]}-{hd[6:]}"
    programs, previews, results = [], [], []
    for rno in range(1, races + 1):
        head = {"race_date": date, "race_stadium_number": jcd, "race_number": rno}
        programs.append({**head, "boats": [
            {"racer_boat_number": n, "racer_number": 4000 + n + rno * 10, "racer_assigned_motor_number": 10 + n,
             "racer_assigned_motor_top_2_percent": motor_2, "racer_assigned_motor_top_3_percent": motor_2 + 15}
            for n in range(1, 7)]})
        previews.append({**head, "boats": [
            {"racer_boat_number": n, "racer_exhibition_time": 6.80 - (0.10 if n == ex_fast else 0.0)} for n in range(1, 7)]})
        results.append({**head, "boats": [
            {"racer_boat_number": n, "racer_number": 4000 + n + rno * 10, "racer_course_number": n,
             "racer_place_number": motor_place[n]} for n in range(1, 7)]})
    return programs, previews, results


def test_good_motor_gets_high_grade_and_old_days_fade():
    book = motors.new_book()
    d0 = motors.ordinal("20261101")
    # 6号艇のモーター（16号）だけ、6コースから毎回1着・展示も一番速い
    place = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
    for i in range(5):
        motors.update_day(book, *make_day(d0 + i, place, ex_fast=6), d0 + i)
    assert book["until"] == d0 + 4
    good = motors.lookup(book, 12, 16, 9999, d0 + 5)
    weak = motors.lookup(book, 12, 15, 9999, d0 + 5)
    assert good["perf"] > 1.0 and good["exd"] > 0.03 and good["mark"] == "◎"
    assert weak["perf"] < 0 and weak["mark"] in ("△", "×")
    assert good["score"] > weak["score"]
    # 同じ日を2回足しても変わらない
    before = copy.deepcopy(book)
    motors.update_day(book, *make_day(d0 + 4, place, ex_fast=6), d0 + 4)
    assert book == before
    # 3か月たつと記録の重みが減り、「データ不足」になる
    later = motors.lookup(book, 12, 16, 9999, d0 + 95)
    assert later["n"] < good["n"] / 4 and later["mark"] == "？"
    # 記録の無いモーター・帳面なし
    assert motors.lookup(book, 12, 99, 1, d0 + 5)["mark"] == "？"
    assert motors.lookup(None, 12, 16, 1, d0 + 5) is None


def test_strong_racer_is_not_counted_as_good_motor():
    book = motors.new_book()
    d0 = motors.ordinal("20261101")
    place = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}
    # 同じ選手（登番4001）が毎日ちがうモーターで勝ち続ける → 選手の力として覚える
    for i in range(12):
        progs, pvs, ress = make_day(d0 + i, place, races=1)
        for rec in progs + ress:
            for b in rec["boats"]:
                b["racer_number"] = 4000 + b["racer_boat_number"]
        for b in progs[0]["boats"]:
            if b["racer_boat_number"] == 1:
                b["racer_assigned_motor_number"] = 50 + i
        motors.update_day(book, progs, pvs, ress, d0 + i)
    # 12日目に初めて乗ったモーター61号: 1着でも、選手がふだんから勝っているので評価はほとんど上がらない
    h = motors.lookup(book, 12, 61, 4001, d0 + 12)
    assert abs(h["perf"]) < 0.1


def test_motor_renewal_discards_old_records():
    book = motors.new_book()
    d0 = motors.ordinal("20261101")
    place = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
    for i in range(5):
        motors.update_day(book, *make_day(d0 + i, place, ex_fast=6), d0 + i)
    # 入れ替え初日の出走表（モーター2連率が全艇0）。帳面はまだ入れ替えを知らないが、前のモーターの記録は使わない
    race = make_race()
    for b in race["boats"]:
        b["motor_2"] = b["motor_3"] = 0
    motors.attach(race, book, d0 + 5)
    assert all(b["motor_hist"]["n"] == 0 for b in race["boats"])
    assert motors.check(race)["unknown"] == [1, 2, 3, 4, 5, 6]
    # その日のレースを足すと、その場の古い記録が消えて新しいモーターの記録だけになる
    motors.update_day(book, *make_day(d0 + 5, {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}, motor_2=0), d0 + 5)
    assert book["reset"]["12"] == d0 + 5
    assert motors.lookup(book, 12, 16, 9999, d0 + 6)["perf"] < 0       # 6着ばかりの新しい16号
    motors.attach(race, book, d0 + 6)                                  # 2日目からは新しいモーターの記録を使う
    assert race["boats"][5]["motor_hist"]["n"] > 0


def test_motor_history_moves_prediction_and_shows_in_ai_text():
    race = make_race()
    base = model.predict(race)["win"]
    hist = {"n": 20.0, "perf": 0.0, "exd": 0.0, "exd_fast": 0.0, "pair": 0.0, "pair_n": 0, "new": False, "score": 0.0,
            "mark": "－", "label": "ふつう"}
    for b in race["boats"]:
        b["motor_hist"] = dict(hist)
    assert model.predict(race)["win"] == base        # 6艇とも同じなら予想は変わらない
    strong = dict(hist, perf=0.6, exd=0.04, exd_fast=0.05, pair=0.03, pair_n=3)
    strong["score"] = motors.W_PERF * strong["perf"] + motors.W_EXD * strong["exd"] + motors.W_EXD_FAST * strong["exd_fast"]
    strong["mark"], strong["label"] = motors.grade(strong)
    race["boats"][3]["motor_hist"] = strong
    assert strong["mark"] == "◎"
    assert model.predict(race)["win"][3] > base[3]   # モーターが出ている4号艇の1着確率が上がる
    weak = dict(hist, perf=-0.6, exd=-0.04, exd_fast=-0.05)
    weak["score"] = motors.W_PERF * weak["perf"] + motors.W_EXD * weak["exd"] + motors.W_EXD_FAST * weak["exd_fast"]
    weak["mark"], weak["label"] = motors.grade(weak)
    race["boats"][0]["motor_hist"] = weak
    mc = motors.check(race, favorite=1)
    assert mc["good"] == [4] and mc["weak"] == [1] and "本命の1号艇" in mc["warning"]

    text = ai.build_race_text(race, service.analyze(race))
    assert "■モーターの近況（機力チェック）" in text
    assert "4号艇 モーター14号: 評価◎" in text and "今節この選手で+0.030秒/3走" in text
    assert "本命の1号艇はモーターが" in text
    assert "「モーターの近況（機力チェック）」を必ず確認する" in ai.build_instructions("バランス")


def test_motor_book_catches_up_from_open_api(monkeypatch, tmp_path):
    d0 = motors.ordinal("20261101")
    frozen = motors.new_book()
    place = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
    motors.update_day(frozen, *make_day(d0, place, ex_fast=6), d0)
    calls = []

    def fake_fetch(kind, hd):
        calls.append((kind, hd))
        dord = motors.ordinal(hd)
        if dord > d0 + 3:                     # 4日目以降はまだ公開されていない
            return []
        return dict(zip(("programs", "previews", "results"), make_day(dord, place, ex_fast=6)))[kind]

    monkeypatch.setattr(motors, "load_book", lambda path=None: frozen)
    monkeypatch.setattr(service.sources, "fetch_openapi_day_raw", fake_fetch)
    monkeypatch.setattr(service, "MOTOR_CACHE_PATH", str(tmp_path / "motor_book.json"))
    monkeypatch.setattr(service, "_motor_state", {"book": None, "tried": {}})
    book = service.motor_book(motors.hd_of(d0 + 5))       # 前日（d0+4）までを足そうとする
    assert book["until"] == d0 + 3 and frozen["until"] == d0          # 取れた日まで進む。元の帳面は書き換えない
    assert (tmp_path / "motor_book.json").exists()
    n = len(calls)
    assert service.motor_book(motors.hd_of(d0 + 5)) is book and len(calls) == n   # すぐには取り直さない
    # 立ち上げ直しても、保存した帳面から続きだけを取る
    monkeypatch.setattr(service, "_motor_state", {"book": None, "tried": {}})
    calls.clear()
    book2 = service.motor_book(motors.hd_of(d0 + 5))
    assert book2["until"] == d0 + 3 and {hd for _, hd in calls} == {motors.hd_of(d0 + 4)}


def _stats(rates, n=40):
    """コースごとの (1着率, 2連対率, 3連対率) から course_stats を作る。"""
    return {str(c): [n, round(n * w), round(n * t2), round(n * t3), 0.15 * n, n] for c, (w, t2, t3) in rates.items()}


def test_course_profile_compares_with_racers_own_level():
    base = {c: (model.BASE_WIN[c - 1], model.BASE_TOP2[c - 1], model.BASE_TOP3[c - 1]) for c in range(1, 7)}
    # 全国平均どおりの選手: 得意も苦手も付かない
    prof = model.course_profile(_stats(base))
    assert all(p["mark"] == "" and abs(p["dev"]) < 0.05 for p in prof.values())
    # どのコースでも平均より上の強い選手: 「全部得意」にはしない（選手自身の力と比べる）
    strong = {c: (min(w + 0.15, 0.95), min(t2 + 0.2, 0.97), min(t3 + 0.15, 0.99)) for c, (w, t2, t3) in base.items()}
    prof = model.course_profile(_stats(strong))
    assert sum(p["mark"] == "得意" for p in prof.values()) <= 1
    # 4コースだけ飛び抜けて良く、2コースだけ悪い選手
    odd = dict(base)
    odd[4] = (0.35, 0.60, 0.80)
    odd[2] = (0.02, 0.10, 0.25)
    prof = model.course_profile(_stats(odd))
    assert prof[4]["mark"] == "得意" and prof[2]["mark"] == "苦手" and prof[1]["mark"] == ""
    assert abs(prof[4]["top3"] - 0.80) < 0.02 and prof[4]["n"] == 40
    # 出走が少ないコースには付けない。成績が無ければ空
    few = _stats(odd)
    few["4"] = [5, 3, 4, 5, 0.7, 5]
    assert model.course_profile(few)[4]["mark"] == ""
    assert model.course_profile({}) == {} and model.course_profile(None) == {}


def test_course_check_and_ai_text():
    base = {c: (model.BASE_WIN[c - 1], model.BASE_TOP2[c - 1], model.BASE_TOP3[c - 1]) for c in range(1, 7)}
    odd = dict(base)
    odd[4] = (0.35, 0.60, 0.80)
    odd[2] = (0.02, 0.10, 0.25)
    race = make_race()
    for b in race["boats"]:
        b["course_stats"] = _stats(odd if b["boat"] in (2, 4) else base)
        b["habits"] = {}
    courses = service.analyze(race)["pred"]["courses"]
    cc = model.course_check(race, courses)
    assert cc["good"] == [(4, 4)] and cc["weak"] == [(2, 2)]
    assert "今日のコースが得意: 4号艇（4コース）" in cc["headline"] and "苦手: 2号艇（2コース）" in cc["headline"]
    text = ai.build_race_text(race, service.analyze(race))
    assert "コース別の3連対率（過去1年）: 1コース" in text
    assert "得意: 4コース / 苦手: 2コース（今日の4コースは得意）" in text
    assert "（今日の2コースは苦手）" in text
    for b in race["boats"]:
        b["course_stats"] = _stats(base)
    assert model.course_check(race, courses)["headline"] == "今日のコースがはっきり得意・苦手な選手はいません"
