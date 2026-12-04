"""모델 B 2라운드: 남은 실험(C1·C3·D2)과 언급량 급증일(이벤트) 분석. D1(SocBERT 미세조정)은 별도로 마지막에 한다.

  python scripts/run_model_b_round2.py --model-a modelA_full.csv --news data/processed/news_approx/news_features.parquet

사전 등록 — 결과를 보기 전에 정했고, 이 파일을 실행 전에 커밋했다.
  이벤트 행: (종목, 날짜)에서 att_spike ≥ ln 2 이고 n_scored ≥ 10.
    att_spike = log1p(그날 감성 채점 글 수) − 직전 20거래일 log1p 평균. 즉 언급량이 평소의 약 2배 이상이고 글이 10개 이상.
    미리 확인한 것은 빈도뿐이다: 테스트 구간 행의 14.0%(1,215행), 이벤트 행이 하나라도 있는 날 62.9%.
  이벤트일: 이벤트 행이 하나 이상 있는 날.
  게이팅: 최종 예측 = A + B̂·1[이벤트 행]. 이벤트가 아닌 종목은 A 그대로.
  1차 지표(주 가설 하나): R0·FinBERT·XGBoost의 게이팅 최종 예측이 이벤트일에서 A 단독보다 IC가 높은가(dev ΔIC).
    holdout(마지막 블록)으로 한 번 확인한다.
  2차 지표: 다른 설정·모델의 게이팅 결과, 이벤트 행만으로 학습한 B(Etr), 이벤트 행과 비이벤트 행 각각에서
    B̂와 횡단면 ε(그날 평균 뺀 잔차)의 풀링 Spearman.

설정(감성 출처 finbert·mix 각각):
  R0   기준. 타깃 ε, 기존 Reddit 피처(1라운드 R0와 같음)                         ridge, xgboost
  C1w  R0 + 최근 가중(반감기 252거래일 지수 가중)                               ridge, xgboost
  C1r  R0 + 롤링 창(최근 504거래일만 학습)                                      ridge, xgboost
  C3   XGBoost 하이퍼파라미터를 학습 구간 내부 walk-forward로 선택                xgboost
       (max_depth 2·3 × 트리 100·200·400 × min_child_weight 20·50·100, 기준은 내부 블록의 A + B̂ IC)
  D2   작은 GRU(hidden 8, 10거래일 창), 타깃 횡단면 ε, 피처 날짜별 z            gru
  Etr  이벤트 행만으로 학습(타깃 횡단면 ε, 기존 Reddit 피처), 이벤트 행에만 적용   ridge, xgboost
결합: plus = A + B̂, lam = A + λ·B̂, rank = 순위(A) + w·순위(B̂), gated = A + B̂·1[이벤트]. Etr은 gated만.
λ·w·하이퍼파라미터는 각 fold 학습 구간 뒤쪽 절반을 3블록 walk-forward로 예측해 고른다(내부는 시드 0 하나).
평가: walk-forward 5블록·purge 3일, dev = 앞 4블록, holdout = 마지막 블록, ΔIC 원형 블록 부트스트랩 95% 구간.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402,F401  — sklearn·xgboost보다 먼저(macOS OpenMP 충돌 방지)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from capstone.models.model_b.experiment import build_features, load_dataset, make_models, walk_forward_folds  # noqa: E402
from capstone.models.model_b.seq_models import fit_predict_rnn, make_windows  # noqa: E402
from run_model_b_round1 import LAMS, SOURCES, WS, cs_z, day_rank, mean_ic, summarize  # noqa: E402

EV_THR, EV_MIN_N = np.log(2), 10
GRID = [dict(max_depth=d, n_estimators=n, min_child_weight=m) for d in (2, 3) for n in (100, 200, 400) for m in (20, 50, 100)]
PLAN = {"R0": ["ridge", "xgboost"], "C1w": ["ridge", "xgboost"], "C1r": ["ridge", "xgboost"], "C3": ["xgboost"],
        "D2": ["gru"], "Etr": ["ridge", "xgboost"]}
SEEDS = [0, 1, 2]
PRIMARY = ("finbert", "R0", "xgboost", "gated")


@dataclass
class Ctx:
    feat: pd.DataFrame
    X: np.ndarray
    Xseq: np.ndarray
    y: np.ndarray
    y_cs: np.ndarray
    day: np.ndarray
    dpos: np.ndarray
    ev: np.ndarray


def load(model_a: Path, news: Path, src: str) -> Ctx:
    td_path, extra_path = SOURCES[src]
    df = load_dataset(model_a, news, REPO_ROOT / td_path)
    feat, sets = build_features(df)
    feat["n_scored"] = df["n_scored"].to_numpy()
    ex = pd.read_parquet(REPO_ROOT / extra_path, columns=["ticker", "day", "att_spike"])
    ex["day"] = pd.to_datetime(ex["day"])
    feat = feat.merge(ex, on=["ticker", "day"], how="left", validate="one_to_one")
    ev = ((feat["att_spike"] >= EV_THR) & (feat["n_scored"] >= EV_MIN_N)).to_numpy()
    cols = sets["reddit"]
    z = cs_z(feat, cols)
    seq_frame = pd.concat([feat[["ticker", "day"]], z], axis=1)
    y = feat["residual"].to_numpy()
    y_cs = (feat["residual"] - feat.groupby("day")["residual"].transform("mean")).to_numpy()
    day = feat["day"].to_numpy()
    dpos = pd.factorize(day, sort=True)[0]
    return Ctx(feat, feat[cols].to_numpy("float32"), make_windows(seq_frame, cols, 10), y, y_cs, day, dpos, ev)


def fit_tab(model, X, y, tr, te, seed, w=None, params=None) -> np.ndarray:
    m = make_models(seed)[model]()
    if params:
        m.set_params(**params)
    if w is None:
        m.fit(X[tr], y[tr])
    elif model == "ridge":
        m.fit(X[tr], y[tr], ridgecv__sample_weight=w)
    else:
        m.fit(X[tr], y[tr], sample_weight=w)
    return m.predict(X[te])


def predict(cfg, model, c: Ctx, tr, te, seeds, params=None) -> np.ndarray:
    if cfg == "D2":
        return np.mean([fit_predict_rnn("gru", c.Xseq, c.y_cs, c.day, tr, te, seed=s, hidden=8) for s in seeds], axis=0)
    y, w = (c.y_cs if cfg == "Etr" else c.y), None
    if cfg == "C1r":
        tr = tr[c.dpos[tr] > c.dpos[tr].max() - 504]
    if cfg == "C1w":
        w = 0.5 ** ((c.dpos[tr].max() - c.dpos[tr]) / 252)
    if cfg == "Etr":
        tr = tr[c.ev[tr]]
    seeds = seeds if model != "ridge" else [0]
    return np.mean([fit_tab(model, c.X, y, tr, te, s, w, params) for s in seeds], axis=0)


def inner_blocks(c: Ctx, tr, purge=3, n_blocks=3):
    ud = np.sort(np.unique(c.day[tr]))
    edges = np.linspace(len(ud) // 2, len(ud), n_blocks + 1).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        yield tr[np.isin(c.day[tr], ud[: max(lo - purge, 1)])], tr[np.isin(c.day[tr], ud[lo:hi])]


def inner_preds(cfg, model, c, tr, params=None):
    idx, pred = [], []
    for fi, vi in inner_blocks(c, tr):
        idx.append(vi); pred.append(predict(cfg, model, c, fi, vi, [0], params))
    return np.concatenate(idx), np.concatenate(pred)


def pooled_spearman(b, eps, mask) -> float:
    if mask.sum() < 30:
        return np.nan
    return float(pd.Series(b[mask]).rank().corr(pd.Series(eps[mask]).rank()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", type=Path, required=True)
    p.add_argument("--news", type=Path, required=True)
    p.add_argument("--sources", nargs="+", default=["finbert", "mix"])
    p.add_argument("--configs", nargs="+", default=list(PLAN))
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/processed/model_b/round2")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows, choices, preds = [], [], None
    for src in args.sources:
        c = load(args.model_a, args.news, src)
        folds = walk_forward_folds(c.feat["day"])
        real, a = c.feat["real_ret"].to_numpy(), c.feat["pred_ret"].to_numpy()
        test = np.zeros(len(c.feat), bool)
        for f in folds:
            test[f.test_idx] = True
        hold = np.zeros(len(c.feat), bool); hold[folds[-1].test_idx] = True
        evday = pd.Series(c.ev).groupby(c.day).transform("any").to_numpy()
        periods = {"dev": test & ~hold, "hold": hold, "all": test}
        if preds is None:
            preds = c.feat[["day", "ticker", "real_ret", "pred_ret", "residual"]].assign(event=c.ev)
            r = {"source": "-", "config": "A only", "model": "chronos-2", "blend": "-"}
            for k, m in periods.items():
                r[f"ic_{k}"] = summarize(c.day, a, a, real, m)["ic"]
                r[f"ev_ic_{k}"] = summarize(c.day, a, a, real, m & evday)["ic"]
            rows.append(r)
            print(f"이벤트 행 {int(c.ev[test].sum())} ({c.ev[test].mean():.3f}), 이벤트일 비율 "
                  f"{pd.Series(evday[test]).groupby(c.day[test]).first().mean():.3f}  |  A IC all {r['ic_all']:.4f}, "
                  f"이벤트일 dev {r['ev_ic_dev']:.4f} / hold {r['ev_ic_hold']:.4f}", flush=True)

        for cfg in args.configs:
            for model in PLAN[cfg]:
                t0 = time.time()
                b = np.full(len(c.feat), np.nan)
                fin = {k: np.full(len(c.feat), np.nan) for k in (["gated"] if cfg == "Etr" else ["plus", "lam", "rank", "gated"])}
                for fi, f in enumerate(folds):
                    tr, te = f.train_idx, f.test_idx
                    params, lam, w = None, 1.0, 1.0
                    if cfg != "Etr":
                        if cfg == "C3":
                            best = None
                            for g in GRID:
                                vi, bv = inner_preds(cfg, model, c, tr, g)
                                s = mean_ic(c.day[vi], a[vi] + bv, real[vi])
                                if best is None or s > best[0]:
                                    best = (s, g, vi, bv)
                            _, params, vi, bv = best
                        else:
                            vi, bv = inner_preds(cfg, model, c, tr)
                        d = c.day[vi]
                        lam = max(LAMS, key=lambda l: mean_ic(d, a[vi] + l * bv, real[vi]))
                        w = max(WS, key=lambda k: mean_ic(d, day_rank(d, a[vi]) + k * day_rank(d, bv), real[vi]))
                    bt = predict(cfg, model, c, tr, te, SEEDS, params)
                    b[te] = bt
                    if "plus" in fin:
                        fin["plus"][te] = a[te] + bt
                        fin["lam"][te] = a[te] + lam * bt
                        fin["rank"][te] = day_rank(c.day[te], a[te]) + w * day_rank(c.day[te], bt)
                    fin["gated"][te] = a[te] + bt * c.ev[te]
                    choices.append({"source": src, "config": cfg, "model": model, "fold": fi, "lam": lam, "w": w,
                                    **({f"p_{k}": v for k, v in params.items()} if params else {})})
                eps = c.y_cs
                sp = {f"sp_ev_{k}": pooled_spearman(b, eps, m & c.ev) for k, m in periods.items()}
                sp.update({f"sp_nonev_{k}": pooled_spearman(b, eps, m & ~c.ev) for k, m in periods.items()})
                for blend, fv in fin.items():
                    tag = f"{src}|{cfg}|{model}|{blend}"
                    preds[tag] = fv
                    r = {"source": src, "config": cfg, "model": model, "blend": blend, **sp}
                    for k, m in periods.items():
                        s = summarize(c.day, fv, a, real, m)
                        r.update({f"ic_{k}": s["ic"], f"d_{k}": s["d"], f"lo_{k}": s["lo"], f"hi_{k}": s["hi"]})
                        s = summarize(c.day, fv, a, real, m & evday)
                        r.update({f"ev_ic_{k}": s["ic"], f"ev_d_{k}": s["d"], f"ev_lo_{k}": s["lo"], f"ev_hi_{k}": s["hi"]})
                    rows.append(r)
                    print(f"  {tag:26s} 전체 dev ΔIC {r['d_dev']:+.4f} hold {r['d_hold']:+.4f} all {r['d_all']:+.4f} | "
                          f"이벤트일 dev ΔIC {r['ev_d_dev']:+.4f} [{r['ev_lo_dev']:+.4f},{r['ev_hi_dev']:+.4f}] hold {r['ev_d_hold']:+.4f}",
                          flush=True)
                print(f"    ({time.time() - t0:.0f}s) 풀링 Spearman(B̂, 횡단면 ε) 이벤트 dev {sp['sp_ev_dev']:+.4f} hold {sp['sp_ev_hold']:+.4f}"
                      f" | 비이벤트 dev {sp['sp_nonev_dev']:+.4f} hold {sp['sp_nonev_hold']:+.4f}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / "results.csv", index=False)
    pd.DataFrame(choices).to_csv(args.out_dir / "choices.csv", index=False)
    preds.to_parquet(args.out_dir / "predictions.parquet", index=False)
    pr = res[(res.source == PRIMARY[0]) & (res.config == PRIMARY[1]) & (res.model == PRIMARY[2]) & (res.blend == PRIMARY[3])]
    if len(pr):
        r = pr.iloc[0]
        print(f"\n[1차 지표] {'|'.join(PRIMARY)} 이벤트일 ΔIC dev {r['ev_d_dev']:+.4f} [{r['ev_lo_dev']:+.4f},{r['ev_hi_dev']:+.4f}] → "
              f"holdout {r['ev_d_hold']:+.4f} [{r['ev_lo_hold']:+.4f},{r['ev_hi_hold']:+.4f}]")
    cand = res[res.config != "A only"].sort_values("d_dev", ascending=False).iloc[0]
    print(f"전체 기준 dev 최고: {cand.source}|{cand.config}|{cand.model}|{cand.blend} dev {cand.d_dev:+.4f} → holdout {cand.d_hold:+.4f}")


if __name__ == "__main__":
    main()
