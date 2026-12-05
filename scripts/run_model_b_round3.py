"""모델 B 3라운드: 서브레딧 분리·글쓴이 적중률 가중 피처 (감성 출처 = 미세조정 SocBERT ft).

  python scripts/build_reddit_round3_features.py
  python scripts/run_model_b_round3.py --model-a modelA_full.csv --news data/processed/news_approx/news_features.parquet

사전 등록 — 결과를 보기 전에 정했고, 이 파일과 피처 스크립트를 실행 전에 커밋했다.
  설정(모두 1라운드 R0 틀: 타깃 ε, 기존 Reddit 피처 수준값 + 아래 추가 피처의 시계열 z와 결측 지표)
    S0  기존 피처만(= D1의 ft · R0, 기준)
    S1  + 서브레딧 분리: sub_wsb_sent_z, sub_oth_sent_z, sub_wsb_n_z, sub_oth_n_z
    S2  + 글쓴이 적중률 가중: smart_sent_z, smart_mass_z
    S3  + 둘 다
  학습 창: full(확장 창, 기본) 과 rolling(최근 504거래일, 2라운드 C1r과 같음) 두 가지.
  모델: ridge, xgboost(시드 3개 평균). 결합: plus(A + B̂), rank(순위 결합, w는 학습 구간 내부 walk-forward로 선택).
  1차 지표(두 개, 아이디어별 하나씩): S1 · full · XGBoost · plus 와 S2 · full · XGBoost · plus 의 dev ΔIC(대 A 단독).
    두 개를 보므로 "개선"은 dev ΔIC 95% 구간 하한 > 0 이고 holdout ΔIC > 0 일 때만 말한다.
    보조로 같은 조합의 S0 대비 dev ΔIC(블록 부트스트랩)도 낸다.
  평가 틀: walk-forward 5블록·purge 3일, dev = 앞 4블록, holdout = 마지막 블록.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from capstone.models.model_b.experiment import daily_ic, make_models, walk_forward_folds  # noqa: E402
from capstone.models.model_b.seq_models import block_bootstrap_ci  # noqa: E402
from run_model_b_round1 import WS, day_rank, load, mean_ic, summarize  # noqa: E402

SUB = ["sub_wsb_sent_z", "sub_oth_sent_z", "sub_wsb_n_z", "sub_oth_n_z"]
SMART = ["smart_sent_z", "smart_mass_z"]
SETS = {"S0": [], "S1": SUB, "S2": SMART, "S3": SUB + SMART}
PRIMARY = [("S1", "full", "xgboost", "plus"), ("S2", "full", "xgboost", "plus")]
SEEDS = [0, 1, 2]


def fit_predict(model, X, y, tr, te):
    seeds = SEEDS if model == "xgboost" else [0]
    out = []
    for s in seeds:
        m = make_models(s)[model](); m.fit(X[tr], y[tr]); out.append(m.predict(X[te]))
    return np.mean(out, axis=0)


def window(tr, dpos, kind):
    return tr[dpos[tr] > dpos[tr].max() - 504] if kind == "rolling" else tr


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", type=Path, required=True)
    p.add_argument("--news", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/processed/model_b/round3")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    feat, base = load(args.model_a, args.news, "ft")
    r3 = pd.read_parquet(REPO_ROOT / "data/processed/reddit_2021_extra/round3_ft.parquet")
    r3["day"] = pd.to_datetime(r3["day"])
    feat = feat.merge(r3[["ticker", "day", *SUB, *SMART]], on=["ticker", "day"], how="left", validate="one_to_one")
    for c in SUB + SMART:
        feat[f"{c}_na"] = feat[c].isna().astype("float32")
        feat[c] = feat[c].fillna(0.0)
    day, real, a, y = (feat[c].to_numpy() for c in ("day", "real_ret", "pred_ret", "residual"))
    dpos = pd.factorize(day, sort=True)[0]
    folds = walk_forward_folds(feat["day"])
    test = np.zeros(len(feat), bool)
    for f in folds:
        test[f.test_idx] = True
    hold = np.zeros(len(feat), bool); hold[folds[-1].test_idx] = True
    periods = {"dev": test & ~hold, "hold": hold, "all": test}

    rows, preds = [], feat[["day", "ticker", "real_ret", "pred_ret", "residual"]].copy()
    for sname, extra in SETS.items():
        cols = base + extra + [f"{c}_na" for c in extra if c.endswith("sent_z")]
        X = feat[cols].to_numpy("float32")
        for win in ("full", "rolling"):
            for model in ("ridge", "xgboost"):
                t0 = time.time()
                fin = {"plus": np.full(len(feat), np.nan), "rank": np.full(len(feat), np.nan)}
                for f in folds:
                    tr, te = window(f.train_idx, dpos, win), f.test_idx
                    # 내부 walk-forward로 순위 결합 가중 w 선택
                    ud = np.sort(np.unique(day[f.train_idx]))
                    edges = np.linspace(len(ud) // 2, len(ud), 4).astype(int)
                    vi_all, bv_all = [], []
                    for lo, hi in zip(edges[:-1], edges[1:]):
                        fi = window(f.train_idx[np.isin(day[f.train_idx], ud[: max(lo - 3, 1)])], dpos, win)
                        vi = f.train_idx[np.isin(day[f.train_idx], ud[lo:hi])]
                        vi_all.append(vi); bv_all.append(fit_predict(model, X, y, fi, vi))
                    vi, bv = np.concatenate(vi_all), np.concatenate(bv_all)
                    w = max(WS, key=lambda k: mean_ic(day[vi], day_rank(day[vi], a[vi]) + k * day_rank(day[vi], bv), real[vi]))
                    bt = fit_predict(model, X, y, tr, te)
                    fin["plus"][te] = a[te] + bt
                    fin["rank"][te] = day_rank(day[te], a[te]) + w * day_rank(day[te], bt)
                for blend, fv in fin.items():
                    tag = f"{sname}|{win}|{model}|{blend}"
                    preds[tag] = fv
                    r = {"set": sname, "window": win, "model": model, "blend": blend}
                    for k, m in periods.items():
                        s = summarize(day, fv, a, real, m)
                        r.update({f"ic_{k}": s["ic"], f"d_{k}": s["d"], f"lo_{k}": s["lo"], f"hi_{k}": s["hi"]})
                    if sname != "S0":
                        base_tag = f"S0|{win}|{model}|{blend}"
                        for k in ("dev", "hold"):
                            mk = periods[k]
                            fr = pd.DataFrame({"day": day[mk], "f": fv[mk], "b": preds[base_tag].to_numpy()[mk], "r": real[mk]})
                            dd = daily_ic(fr, "f", "r") - daily_ic(fr, "b", "r")
                            r[f"vsS0_{k}"], r[f"vsS0_lo_{k}"], r[f"vsS0_hi_{k}"] = block_bootstrap_ci(dd.to_numpy())
                    rows.append(r)
                    vs = f"  vs S0 dev {r['vsS0_dev']:+.4f}" if sname != "S0" else ""
                    print(f"  {tag:28s} dev ΔIC {r['d_dev']:+.4f} [{r['lo_dev']:+.4f},{r['hi_dev']:+.4f}]  hold {r['d_hold']:+.4f} "
                          f"[{r['lo_hold']:+.4f},{r['hi_hold']:+.4f}]  all IC {r['ic_all']:.4f} ({r['d_all']:+.4f}){vs}", flush=True)
                print(f"    ({time.time() - t0:.0f}s)", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / "results.csv", index=False)
    preds.to_parquet(args.out_dir / "predictions.parquet", index=False)
    print("\n[1차 지표]")
    for s, wn, m, b in PRIMARY:
        r = res[(res.set == s) & (res.window == wn) & (res.model == m) & (res.blend == b)].iloc[0]
        ok = r["lo_dev"] > 0 and r["d_hold"] > 0
        print(f"  {s}|{wn}|{m}|{b}: dev ΔIC {r['d_dev']:+.4f} [{r['lo_dev']:+.4f},{r['hi_dev']:+.4f}] → holdout {r['d_hold']:+.4f}  "
              f"vs S0 dev {r['vsS0_dev']:+.4f} [{r['vsS0_lo_dev']:+.4f},{r['vsS0_hi_dev']:+.4f}]  → {'개선' if ok else '개선 아님'}")


if __name__ == "__main__":
    main()
