"""S2 최고 조합(수작업 시간 특징 + 티커, XGBoost)의 반복성 확인: 소스별, 앞/뒤 기간별.

  python scripts/run_model_b_robust.py --model-a modelA_full.csv --daily-feats daily_feats_full.npz

미리 정한 판정 기준: ΔIC 95% 구간이 0을 제외하고, 그 결과가 둘 이상의 소스 또는 기간에서 일관될 것.
'티커만' 대조군도 같은 분할에서 함께 낸다(티커만으로도 ΔIC가 생기므로 텍스트 몫은 그 차이로 본다).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from capstone.models.model_b import temporal as tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a", required=True)
    ap.add_argument("--daily-feats", required=True)
    ap.add_argument("--models", default="xgb,ridge")
    ap.add_argument("--out-dir", default="data/processed/model_b/temporal")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    panel = tp.load_panel(args.model_a)
    sources, _ = tp.sources_from_npz(np.load(args.daily_feats), panel)
    d, t = panel.eps.shape
    eye = np.broadcast_to(np.eye(t), (d, t, t)).copy()
    feats = {"ticker": eye}
    for name, keep in [("news", ["news"]), ("red", ["red"]), ("both", ["news", "red"])]:
        hc, _ = tp.handcrafted({s: sources[s] for s in keep})
        feats[f"handcrafted+ticker[{name}]"] = np.concatenate([hc, eye], axis=-1)
    folds = tp.walk_forward(d)
    periods = {"all": folds, "early(f0-2)": folds[:3], "late(f3-4)": folds[3:]}
    rows = []
    for fname, z in feats.items():
        for m in args.models.split(","):
            eps_hat = tp.run_method(panel, z, tp.tabular_method(m), folds)
            for pname, fs in periods.items():
                r = tp.evaluate(panel, eps_hat, fs)
                rows.append({"features": fname, "model": m, "period": pname, **r})
                print(f"{fname:28s} {m:5s} {pname:12s} dIC={r['d_ic']:+.4f} [{r['d_lo']:+.4f},{r['d_hi']:+.4f}]", flush=True)
    pd.DataFrame(rows).to_csv(out / "results_robust.csv", index=False)


if __name__ == "__main__":
    main()
