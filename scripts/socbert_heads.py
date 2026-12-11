"""SocBERT 임베딩 위의 감성 분류기(헤드) 학습·평가·전체 채점.

  python scripts/socbert_heads.py --stage prep     # 라벨 데이터 임베딩 + Reddit 약지도 라벨(가림) 임베딩
  python scripts/socbert_heads.py --stage train    # 헤드 학습·선택·평가 (Reddit 홀드아웃 평가는 전체 임베딩이 있어야 함)
  python scripts/socbert_heads.py --stage score    # 전체 Reddit 임베딩 → 글 단위 점수 parquet (헤드별)

헤드 두 개:
  tweet : 금융 트윗 라벨(TimKoornstra/financial-tweets-sentiment, MIT)만으로 학습 — 원래 계획(Report-2).
  mix   : tweet + Reddit 포지션 약지도 라벨(첫 테스트 블록 시작 2023-04-19 이전 글만, 라벨 단어는 <mask>).
라벨 통일: 0 = 부정/약세, 1 = 중립, 2 = 긍정/강세. 점수 = P(긍정) − P(부정) (FinBERT와 같은 범위).
평가: zeroshot/twitter-financial-news-sentiment 검증셋(학습에서 같은 문장 제거) macro-F1,
      Reddit 약지도 홀드아웃(2023-04-19 이후 글, 원문 그대로)에서 강세/약세 부호 정확도. FinBERT도 같은 셋으로 잰다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from capstone.features.sentiment.socbert import SocbertEncoder, mask_label_words, weak_label  # noqa: E402

LAB = REPO_ROOT / "data/raw/labeled_sentiment"
EMB = REPO_ROOT / "data/interim/reddit_2021/socbert_emb"
OUT = REPO_ROOT / "data/interim/reddit_2021/socbert_heads"
TEST_START = pd.Timestamp("2023-04-19")
NAMES = np.array(["negative", "neutral", "positive"])


def load_tweets() -> tuple[pd.DataFrame, pd.DataFrame]:
    tim = pd.read_parquet(LAB / "tim/data/train-00000-of-00001.parquet").rename(columns={"tweet": "text"})
    tim["y"] = tim["sentiment"].map({0: 1, 1: 2, 2: 0})
    zs = pd.read_csv(LAB / "zeroshot/sent_valid.csv")
    zs["y"] = zs["label"].map({0: 0, 1: 2, 2: 1})
    norm = lambda s: s.str.strip().str.lower()   # noqa: E731
    tim = tim[~norm(tim["text"]).isin(set(norm(zs["text"])))].drop_duplicates("text").reset_index(drop=True)
    return tim[["text", "y"]], zs[["text", "y"]]


def reddit_weak() -> pd.DataFrame:
    ids = pd.read_parquet(REPO_ROOT / "data/interim/reddit_2021/sentiment_scores.parquet", columns=["article_id", "sent_score"])
    pc = pd.read_parquet(REPO_ROOT / "data/interim/reddit_2021/posts_comments.parquet",
                         columns=["article_id", "text_for_sentiment", "attributed_day"])
    d = ids.merge(pc, on="article_id", how="left", validate="one_to_one")
    d["y"] = d["text_for_sentiment"].map(weak_label)
    d = d[d["y"].notna()].copy()
    d["y"] = d["y"].map({0: 0, 1: 2}).astype(int)
    d["pre_test"] = pd.to_datetime(d["attributed_day"]) < TEST_START
    return d.reset_index(drop=True)


def stage_prep(rev: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tim, zs = load_tweets()
    w = reddit_weak()
    pre = w[w["pre_test"]].reset_index(drop=True)
    print(f"tweets 학습 {len(tim):,} (분포 {tim['y'].value_counts().sort_index().tolist()}), zeroshot 검증 {len(zs):,}")
    print(f"Reddit 약지도: 전체 {len(w):,} (강세 {int((w['y'] == 2).sum()):,} / 약세 {int((w['y'] == 0).sum()):,}), "
          f"2023-04-19 이전 {len(pre):,}, 이후(홀드아웃) {int((~w['pre_test']).sum()):,}")
    enc = SocbertEncoder(rev)
    np.save(OUT / "tim.npy", enc.encode(tim["text"].tolist())); tim.to_parquet(OUT / "tim.parquet", index=False)
    np.save(OUT / "zs.npy", enc.encode(zs["text"].tolist())); zs.to_parquet(OUT / "zs.parquet", index=False)
    masked = [mask_label_words(t, enc.tok.mask_token) for t in pre["text_for_sentiment"]]
    np.save(OUT / "reddit_weak_pre_masked.npy", enc.encode(masked))
    pre[["article_id", "attributed_day", "y"]].to_parquet(OUT / "reddit_weak_pre.parquet", index=False)
    w.loc[~w["pre_test"], ["article_id", "attributed_day", "y", "sent_score"]].to_parquet(OUT / "reddit_weak_holdout.parquet", index=False)
    # FinBERT(기존 리비전) 점수: zeroshot 검증셋
    from capstone.features.sentiment.finbert import FinbertScorer
    fb = FinbertScorer("ProsusAI/finbert", "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031", 512, 64, "auto", "auto")
    from capstone.features.sentiment.finbert import LABELS
    probs = fb.score(zs["text"].tolist())
    pd.DataFrame(probs, columns=[f"p_{lab[:3]}" for lab in LABELS]).to_parquet(OUT / "zs_finbert.parquet", index=False)
    print("prep 완료")


def _candidates(seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    c = {f"logreg_C{C:g}": (lambda C=C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced")))
         for C in (0.01, 0.1, 1.0)}
    c["mlp_256"] = lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True,
                                                                         validation_fraction=0.15, n_iter_no_change=5, random_state=seed))
    return c


def _score(probs: np.ndarray) -> np.ndarray:
    return probs[:, 2] - probs[:, 0]


def load_all_embeddings() -> tuple[pd.Series, np.ndarray]:
    shards = sorted(EMB.glob("shard_*.npy"))
    ids = pd.concat([pd.read_parquet(str(s).replace(".npy", ".ids.parquet"))["article_id"] for s in shards], ignore_index=True)
    return ids, np.concatenate([np.load(s) for s in shards]).astype(np.float32)


def stage_train(seed: int) -> None:
    import joblib
    from sklearn.metrics import accuracy_score, f1_score

    tim, zs = pd.read_parquet(OUT / "tim.parquet"), pd.read_parquet(OUT / "zs.parquet")
    Xt, Xz = np.load(OUT / "tim.npy").astype(np.float32), np.load(OUT / "zs.npy").astype(np.float32)
    pre = pd.read_parquet(OUT / "reddit_weak_pre.parquet")
    Xr = np.load(OUT / "reddit_weak_pre_masked.npy").astype(np.float32)
    rng = np.random.default_rng(seed)
    t_val = rng.random(len(tim)) < 0.1                        # 트윗 선택용 10%
    r_val = (pre["attributed_day"] >= pre["attributed_day"].quantile(0.8)).to_numpy()   # Reddit 선택용: 시간상 마지막 20%

    def rd_acc(m, X, y):   # 강세/약세 부호 정확도
        s = _score(m.predict_proba(X)); return float(((s > 0) == (y == 2)).mean())

    report, heads = {}, {}
    for head in ["tweet", "mix"]:
        X_fit, y_fit = Xt[~t_val], tim["y"].to_numpy()[~t_val]
        if head == "mix":
            X_fit = np.vstack([X_fit, Xr[~r_val]]); y_fit = np.concatenate([y_fit, pre["y"].to_numpy()[~r_val]])
        best = None
        for name, make in _candidates(seed).items():
            m = make().fit(X_fit, y_fit)
            f1 = f1_score(tim["y"].to_numpy()[t_val], m.predict(Xt[t_val]), average="macro")
            sel = f1 if head == "tweet" else (f1 + rd_acc(m, Xr[r_val], pre["y"].to_numpy()[r_val])) / 2
            print(f"  {head:5s} {name:12s} 트윗 선택셋 macro-F1 {f1:.3f}  선택 지표 {sel:.3f}", flush=True)
            if best is None or sel > best[0]:
                best = (sel, name)
        name = best[1]
        X_all, y_all = Xt, tim["y"].to_numpy()
        if head == "mix":
            X_all = np.vstack([X_all, Xr]); y_all = np.concatenate([y_all, pre["y"].to_numpy()])
        m = _candidates(seed)[name]().fit(X_all, y_all)
        heads[head] = m
        joblib.dump(m, OUT / f"head_{head}.joblib")
        pz = m.predict(Xz)
        report[head] = {"chosen": name, "zs_macro_f1": float(f1_score(zs["y"], pz, average="macro")), "zs_acc": float(accuracy_score(zs["y"], pz))}

    fbz = pd.read_parquet(OUT / "zs_finbert.parquet")
    pf = np.select([fbz["p_pos"] >= np.maximum(fbz["p_neg"], fbz["p_neu"]), fbz["p_neg"] >= fbz["p_neu"]], [2, 0], 1)
    report["finbert"] = {"zs_macro_f1": float(f1_score(zs["y"], pf, average="macro")), "zs_acc": float(accuracy_score(zs["y"], pf))}

    hold = pd.read_parquet(OUT / "reddit_weak_holdout.parquet")
    meta = json.loads((EMB / "_meta.json").read_text())
    n_total = len(pd.read_parquet(REPO_ROOT / "data/interim/reddit_2021/sentiment_scores.parquet", columns=["article_id"]))
    if len(list(EMB.glob("shard_*.npy"))) == -(-n_total // meta["shard_size"]):
        ids, E = load_all_embeddings()
        pos = pd.Series(np.arange(len(ids)), index=ids.values)
        Xh = E[pos.loc[hold["article_id"]].to_numpy()]
        yb = (hold["y"] == 2).to_numpy()
        for head, m in heads.items():
            report[head]["reddit_holdout_sign_acc"] = float(((_score(m.predict_proba(Xh)) > 0) == yb).mean())
        report["finbert"]["reddit_holdout_sign_acc"] = float(((hold["sent_score"] > 0) == yb).mean())
        report["reddit_holdout_n"] = int(len(hold))
    else:
        print("전체 임베딩이 아직 없어 Reddit 홀드아웃 평가는 건너뜀")
    (OUT / "heads_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


def stage_score() -> None:
    import joblib
    ids, E = load_all_embeddings()
    n_expected = len(pd.read_parquet(REPO_ROOT / "data/interim/reddit_2021/sentiment_scores.parquet", columns=["article_id"]))
    if len(ids) != n_expected:
        raise SystemExit(f"임베딩 {len(ids):,}건 ≠ 점수 대상 {n_expected:,}건 — 추출이 끝났는지 확인")
    for head in ["tweet", "mix"]:
        m = joblib.load(OUT / f"head_{head}.joblib")
        P = np.concatenate([m.predict_proba(E[i:i + 200_000]) for i in range(0, len(E), 200_000)])
        df = pd.DataFrame({"article_id": ids, "p_neg": P[:, 0], "p_neu": P[:, 1], "p_pos": P[:, 2]})
        df["sent_score"] = df["p_pos"] - df["p_neg"]
        df["sent_label"] = NAMES[P.argmax(1)]
        df.to_parquet(OUT / f"scores_{head}.parquet", index=False)
        print(f"{head}: {len(df):,}건, 평균 {df['sent_score'].mean():.3f}, 라벨 분포 {df['sent_label'].value_counts(normalize=True).round(3).to_dict()}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["prep", "train", "score"], required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rev = json.loads((EMB / "_meta.json").read_text())["revision"]
    {"prep": lambda: stage_prep(rev), "train": lambda: stage_train(args.seed), "score": stage_score}[args.stage]()


if __name__ == "__main__":
    main()
