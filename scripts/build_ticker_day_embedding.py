"""글 단위 SocBERT 임베딩 → (ticker, 귀속 거래일) 평균 임베딩 (모델 B '시장 라벨 헤드' 입력).

  python scripts/build_ticker_day_embedding.py

감성 집계와 같은 글 집합(20자 미만 is_short 제외)을 쓰고, 표본 수집분은 sample_weight 가중 평균한다.
글이 없는 종목·일은 0 벡터 + has_emb=False. 출력: data/processed/reddit_2021_socbert/ticker_day_emb.parquet (e0…e767).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from socbert_heads import load_all_embeddings  # noqa: E402


def main() -> None:
    ids, E = load_all_embeddings()
    at = pd.read_parquet(REPO_ROOT / "data/processed/reddit_2021/article_ticker.parquet",
                         columns=["article_id", "ticker", "attributed_day", "is_short", "sample_weight"])
    at = at[~at["is_short"]]
    pos = pd.Series(np.arange(len(ids)), index=ids.values)
    at = at[at["article_id"].isin(pos.index)]
    grid = pd.read_parquet(REPO_ROOT / "data/processed/reddit_2021/ticker_day_sentiment.parquet", columns=["ticker", "day"])
    grid["day"] = pd.to_datetime(grid["day"])
    key = pd.Series(np.arange(len(grid)), index=pd.MultiIndex.from_frame(grid))
    row = key.reindex(pd.MultiIndex.from_arrays([at["ticker"], at["attributed_day"]])).to_numpy()
    ok = ~np.isnan(row)
    w = at["sample_weight"].fillna(1.0).to_numpy()[ok]
    M = sparse.csr_matrix((w, (row[ok].astype(int), np.arange(ok.sum()))), shape=(len(grid), ok.sum()))
    S = M @ E[pos.loc[at["article_id"].to_numpy()[ok]].to_numpy()]
    wsum = np.asarray(M.sum(1)).ravel()
    has = wsum > 0
    S[has] /= wsum[has, None]
    out = pd.concat([grid.reset_index(drop=True), pd.DataFrame(S.astype(np.float32), columns=[f"e{i}" for i in range(E.shape[1])])], axis=1)
    out["has_emb"] = has
    path = REPO_ROOT / "data/processed/reddit_2021_socbert/ticker_day_emb.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    print(f"{path}: {len(out)}행, 글 있는 칸 {has.mean():.3f}, 사용 글×종목 {int(ok.sum()):,}")


if __name__ == "__main__":
    main()
