"""모델 B 하이브리드 BiLSTM 실험 (S3: DFBL 대응, S4: MRBL 대응).

  python scripts/run_model_b_bilstm.py --model-a exp1_chronos2_H3.csv --news news_full.parquet \
      --reddit reddit_full.parquet [--daily-feats daily_feats_full.npz] --k 10 --seeds 0,1,2,3,4

방법 (fold마다; 학습 구간 = 테스트 시작 3거래일 전까지)
  - bilstm        : 백본을 학습 구간 전체(앞 80% 적합 / purge / 뒤 20% 조기 종료)로 ε 회귀, 헤드 출력이 ε̂.
                    논문의 'BiLSTM + Softmax' 대응.
  - dfbl_<m>      : 학습 구간 앞 70%로 백본(ε 회귀) 학습 → 고정 → purge 뒤 30%와 테스트의 딥 특징으로 m 학습.
                    논문 DFBL 대응. 논문과 달리 교차적합(백본과 2단계가 다른 날짜를 쓴다).
  - mrbl_<m>      : 같은 분할에서 백본을 [ε, |3일 수익률|, 3일 실현 변동성]으로 동시 학습 → 예측 3개 + 티커로 m 학습.
                    논문 MRBL 대응. m=dt는 해석 가능한 얕은 트리.
시드별 결과와, 시드 평균 ε̂(앙상블)의 결과를 함께 낸다.

소스별 일 특징: [글 유무, log 글 수, FinBERT 평균, 감성 유무] (+ --daily-feats가 있으면 MiniLM 평균 임베딩의 PCA 성분).
PCA는 fold마다 그 fold의 백본 학습 날짜에서만 적합한다.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from capstone.models.model_b import bilstm as bl
from capstone.models.model_b import temporal as tp


def pca_feats(emb: np.ndarray, has: np.ndarray, fit_days: np.ndarray, n: int) -> np.ndarray:
    """emb (D,T,E) → (D,T,n). 글 있는 칸만으로 평균·주성분을 fit_days에서 계산. 글 없는 칸은 0."""
    x = emb[fit_days][has[fit_days]].astype(np.float64)
    mu = x.mean(0)
    _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
    z = (emb.astype(np.float64) - mu) @ vt[:n].T
    z /= z[fit_days][has[fit_days]].std(0) + 1e-9
    return np.where(has[..., None], z, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a", required=True)
    ap.add_argument("--news", default=None, help="글 단위 parquet. 생략하면 --daily-feats의 글 수·FinBERT를 쓴다")
    ap.add_argument("--reddit", default=None)
    ap.add_argument("--no-emb", action="store_true", help="--daily-feats가 있어도 임베딩 PCA는 넣지 않는다")
    ap.add_argument("--daily-feats", default=None, help="S1 노트북 출력 npz (없으면 감성·언급량만)")
    ap.add_argument("--pca", type=int, default=16)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--rnn", default="lstm")
    ap.add_argument("--size", default="small", choices=["small", "paper"])
    ap.add_argument("--sources", default="news,red")
    ap.add_argument("--stage2", default="ridge,rf,xgb")
    ap.add_argument("--mrbl-stage2", default="dt,ridge")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", default="data/processed/model_b/temporal")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"k{args.k}_{args.rnn}_{args.size}_{args.sources.replace(',', '+')}{'_emb' if (args.daily_feats and not args.no_emb) else ''}"

    panel = tp.load_panel(args.model_a)
    src_names = args.sources.split(",")
    z = np.load(args.daily_feats) if args.daily_feats else None
    if args.news and args.reddit:
        cols = ["ticker", "day", "sent_score"]
        paths = {"news": args.news, "red": args.reddit}
        sources = {s: tp.daily_source(pd.read_parquet(paths[s], columns=cols), panel) for s in src_names}
        emb = tp.sources_from_npz(z, panel, src_names)[1] if z is not None else None
    elif z is not None:
        sources, emb = tp.sources_from_npz(z, panel, src_names)
    else:
        raise SystemExit("--news/--reddit 또는 --daily-feats 가 필요하다")
    if args.no_emb:
        emb = None
    base = {s: tp.daily_tensor({s: sources[s]})[0] for s in src_names}
    d, t = panel.eps.shape
    static = np.broadcast_to(np.eye(t), (d, t, t)).copy()
    targets_eps = panel.eps[..., None]
    targets_mt = bl.market_targets(panel)
    folds = tp.walk_forward(d)
    cfg = bl.NetConfig(rnn=args.rnn)
    if args.size == "paper":
        cfg = bl.NetConfig(rnn=args.rnn, hidden=(128, 64), fusion=320, static_dim=64, dense=(64, 32, 32), weight_decay=5e-3)

    def seqs_for(fit_days):
        out_ = []
        for s in src_names:
            x = base[s]
            if emb is not None:
                x = np.concatenate([x, pca_feats(emb[s], sources[s]["cnt"] > 0, fit_days, args.pca)], axis=-1)
            out_.append(tp.sequences(x, args.k).astype(np.float32))
        return out_

    seeds = list(map(int, args.seeds.split(",")))
    methods = ["bilstm"] + [f"dfbl_{m}" for m in args.stage2.split(",")] + [f"mrbl_{m}" for m in args.mrbl_stage2.split(",")]
    preds = {m: np.full((len(seeds), d, t), np.nan) for m in methods}
    logs = []
    t0 = time.time()
    for fi, (tr, te) in enumerate(folds):
        bb, s2 = bl.crossfit_split(tr)
        sq_full = seqs_for(tp.inner_split(tr)[0])
        sq_bb = seqs_for(tp.inner_split(bb)[0])
        for si, seed in enumerate(seeds):
            # (1) 단독 BiLSTM
            fit_d, val_d = tp.inner_split(tr)
            f = bl.fit_net(sq_full, static, targets_eps, fit_d, val_d, cfg, seed)
            preds["bilstm"][si, te] = bl.predict(f, sq_full, static, te)[0][..., 0]
            logs.append({"fold": fi, "seed": seed, "net": "full", "epochs": len(f.history), "best_val": float(min(f.history))})
            # (2) DFBL: 앞 70% 백본 → 딥 특징 → 2단계
            fit_d, val_d = tp.inner_split(bb)
            f = bl.fit_net(sq_bb, static, targets_eps, fit_d, val_d, cfg, seed)
            logs.append({"fold": fi, "seed": seed, "net": "dfbl", "epochs": len(f.history), "best_val": float(min(f.history))})
            zf = np.full((d, t, cfg.dense[-1]), np.nan)
            days2 = np.concatenate([s2, te])
            zf[days2] = bl.predict(f, sq_bb, static, days2)[1]
            for m in args.stage2.split(","):
                preds[f"dfbl_{m}"][si, te] = tp.tabular_method(m, seed)(zf, panel.eps, s2, te)
            # (3) MRBL: 멀티태스크 백본 → 예측 3개 + 티커 → 2단계
            f = bl.fit_net(sq_bb, static, targets_mt, fit_d, val_d, cfg, seed)
            logs.append({"fold": fi, "seed": seed, "net": "mrbl", "epochs": len(f.history), "best_val": float(min(f.history))})
            zm = np.full((d, t, 3 + t), np.nan)
            zm[days2] = np.concatenate([bl.predict(f, sq_bb, static, days2)[0], static[days2]], axis=-1)
            for m in args.mrbl_stage2.split(","):
                preds[f"mrbl_{m}"][si, te] = tp.tabular_method(m, seed)(zm, panel.eps, s2, te)
            print(f"fold {fi} seed {seed} done ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for m in methods:
        for si, seed in enumerate(seeds):
            rows.append({"tag": tag, "method": m, "seed": seed, **tp.evaluate(panel, preds[m][si], folds)})
        rows.append({"tag": tag, "method": m, "seed": "mean", **tp.evaluate(panel, preds[m].mean(0), folds)})
        r = rows[-1]
        print(f"{m:12s} seed-avg ic_eps={r['ic_eps']:+.4f} dIC={r['d_ic']:+.4f} [{r['d_lo']:+.4f},{r['d_hi']:+.4f}] r2c={r['r2_vs_const']:+.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(out / f"results_bilstm_{tag}.csv", index=False)
    np.savez_compressed(out / f"eps_hat_bilstm_{tag}.npz", **{m: p.mean(0) for m, p in preds.items()})
    (out / f"run_bilstm_{tag}.json").write_text(json.dumps({"args": vars(args), "cfg": cfg.__dict__, "logs": logs}, indent=1, default=str))


if __name__ == "__main__":
    main()
