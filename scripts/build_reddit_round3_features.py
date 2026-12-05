"""모델 B 3라운드 피처: 서브레딧 분리 감성, 글쓴이 적중률 가중 감성 (감성 점수는 미세조정 SocBERT ft).

  python scripts/build_reddit_round3_features.py

출력: data/processed/reddit_2021_extra/round3_ft.parquet (ticker, day, 아래 피처의 원값과 시계열 z)
모든 글은 기존 집계와 같이 is_short 제외, sample_weight 가중, attributed_day 기준이다.

1) 서브레딧 분리(사전 등록 그룹): wsb = wallstreetbets, other = 나머지 전부(AMD_Stock, stocks, NVDA_Stock, investing,
   StockMarket, Semiconductors). 그룹별 종목·일 가중 평균 감성(sub_wsb_sent, sub_oth_sent)과 글 수(sub_wsb_n, sub_oth_n).
2) 글쓴이 적중률 가중:
   - 글 단위 "적중" = 감성 부호(|sent_score| ≥ 0.2인 글만)와, 그 종목의 귀속일 기준 3일 수익률을 그날 10종목 평균으로 뺀 값
     (횡단면 상대 수익률)의 부호가 같은가. 모델 A CSV의 real_ret(= t→t+3 수익률)을 쓴다.
   - 결과는 귀속일 + 4거래일에 확정된 것으로 보고, 그날부터만 글쓴이 성적에 넣는다(3일 수익률 + 1일 여유 → 누수 없음).
   - 글쓴이 적중률 = (적중 + 5) / (판정 글 수 + 10) (0.5 쪽으로 축소), 가중치 w = max(적중률 − 0.5, 0).
   - 종목·일 피처: smart_sent = Σ w·sample_weight·sent / Σ w·sample_weight (가중 합이 0이면 결측), smart_mass = log1p(1000·Σ w·sample_weight).
   - 적중 판정용 수익률은 2021-01-04 ~ 2026-09-30 구간(모델 A CSV 범위)만 존재한다.
시계열 z: 종목별 직전 60거래일 평균·표준편차(최소 20일)로 표준화, ±5로 자르고 결측은 0 + 결측 지표(실험 스크립트에서).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_A = REPO_ROOT.parent / "02_데이터공유/modelB_artifact_data_20261124/modelA_full.csv"
SCORES = REPO_ROOT / "data/interim/reddit_2021/socbert_ft/scores_ft.parquet"
OUT = REPO_ROOT / "data/processed/reddit_2021_extra/round3_ft.parquet"
NEUTRAL_BAND, PRIOR_HITS, PRIOR_N, RESOLVE_LAG = 0.2, 5.0, 10.0, 4


def wmean(df: pd.DataFrame, w: str, x: str, keys: list[str]) -> pd.DataFrame:
    g = df.assign(_wx=df[w] * df[x]).groupby(keys)
    return pd.DataFrame({"sum_w": g[w].sum(), "sum_wx": g["_wx"].sum()})


def ts_z(td: pd.DataFrame, col: str) -> pd.Series:
    g = td.groupby("ticker", sort=False)[col]
    mu = g.transform(lambda s: s.shift(1).rolling(60, min_periods=20).mean())
    sd = g.transform(lambda s: s.shift(1).rolling(60, min_periods=20).std())
    return ((td[col] - mu) / sd.replace(0, np.nan)).clip(-5, 5)


def main() -> None:
    a = pd.read_csv(MODEL_A, parse_dates=["date"]).rename(columns={"date": "day"})
    a["ticker"] = a["ticker"].replace({"GOOG": "GOOGL"})
    a["r_cs"] = a["real_ret"] - a.groupby("day")["real_ret"].transform("mean")
    days = np.sort(a["day"].unique())
    dpos = pd.Series(np.arange(len(days)), index=days)
    grid = a[["ticker", "day"]].copy()

    at = pd.read_parquet(REPO_ROOT / "data/processed/reddit_2021/article_ticker.parquet",
                         columns=["article_id", "ticker", "attributed_day", "is_short", "sample_weight", "subreddit", "author_hash"])
    at = at[~at["is_short"]].rename(columns={"attributed_day": "day"})
    at["sw"] = at["sample_weight"].fillna(1.0)
    at = at.merge(pd.read_parquet(SCORES, columns=["article_id", "sent_score"]), on="article_id")
    at = at[at["day"].isin(dpos.index)]

    # 1) 서브레딧 분리
    at["grp"] = np.where(at["subreddit"] == "wallstreetbets", "wsb", "oth")
    td = grid.copy()
    for grp in ("wsb", "oth"):
        s = wmean(at[at["grp"] == grp], "sw", "sent_score", ["ticker", "day"])
        s[f"sub_{grp}_sent"] = s["sum_wx"] / s["sum_w"]
        s[f"sub_{grp}_n"] = np.log1p(at[at["grp"] == grp].groupby(["ticker", "day"]).size())
        td = td.merge(s[[f"sub_{grp}_sent", f"sub_{grp}_n"]].reset_index(), on=["ticker", "day"], how="left")
        td[f"sub_{grp}_n"] = td[f"sub_{grp}_n"].fillna(0.0)

    # 2) 글쓴이 적중률(확정 시점 기준 누적)
    j = at[at["author_hash"].notna() & (at["sent_score"].abs() >= NEUTRAL_BAND)].merge(a[["ticker", "day", "r_cs"]], on=["ticker", "day"])
    j["hit"] = (np.sign(j["sent_score"]) == np.sign(j["r_cs"])).astype(float)
    j["resolve_pos"] = dpos.loc[j["day"].to_numpy()].to_numpy() + RESOLVE_LAG
    rec = j.groupby(["author_hash", "resolve_pos"]).agg(h=("hit", "sum"), n=("hit", "size")).reset_index().sort_values(["author_hash", "resolve_pos"])
    rec[["H", "N"]] = rec.groupby("author_hash")[["h", "n"]].cumsum()
    # 각 글에 대해: 그 글 귀속일 시점까지 확정된 글쓴이 누적 성적
    at = at[at["author_hash"].notna()].copy()
    at["pos"] = dpos.loc[at["day"].to_numpy()].to_numpy()
    at = at.sort_values("pos")
    rec = rec.sort_values("resolve_pos")
    m = pd.merge_asof(at, rec[["author_hash", "resolve_pos", "H", "N"]], left_on="pos", right_on="resolve_pos", by="author_hash",
                      direction="backward", allow_exact_matches=True)
    m[["H", "N"]] = m[["H", "N"]].fillna(0.0)
    acc = (m["H"] + PRIOR_HITS) / (m["N"] + PRIOR_N)
    m["w"] = (acc - 0.5).clip(lower=0) * m["sw"]
    s = wmean(m, "w", "sent_score", ["ticker", "day"])
    s["smart_sent"] = (s["sum_wx"] / s["sum_w"]).where(s["sum_w"] > 0)
    s["smart_mass"] = np.log1p(1000 * s["sum_w"])
    td = td.merge(s[["smart_sent", "smart_mass"]].reset_index(), on=["ticker", "day"], how="left")
    td["smart_mass"] = td["smart_mass"].fillna(0.0)

    td = td.sort_values(["ticker", "day"]).reset_index(drop=True)
    cols = ["sub_wsb_sent", "sub_oth_sent", "sub_wsb_n", "sub_oth_n", "smart_sent", "smart_mass"]
    for c in cols:
        td[f"{c}_z"] = ts_z(td, c)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    td.to_parquet(OUT, index=False)
    print(f"{OUT}: {len(td)}행, 판정 글 {len(j):,}, 가중>0 글 비율 {(m['w'] > 0).mean():.3f}")
    print("결측률 " + ", ".join(f"{c} {td[c].isna().mean():.3f}" for c in cols))


if __name__ == "__main__":
    main()
