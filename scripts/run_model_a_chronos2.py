"""모델 A(Chronos-2) 실행기: 모델 B 입력 파일 modelA_full.csv를 만든다.

  python scripts/run_model_a_chronos2.py                       # 2021-01-01 ~ 2026-09-30, 다운로드부터
  python scripts/run_model_a_chronos2.py --inputs data/processed/model_a/modelA_inputs.parquet   # 저장된 입력 재사용

기본 실행은 yfinance·미 재무부에서 받은 입력을 modelA_inputs.parquet으로 저장하고 이어서 예측한다.
--inputs를 주면 다운로드를 건너뛰고 저장된 입력으로 예측만 한다. 입력이 요청 기간을 덮지 못하면 멈춘다.
출력의 열과 티커 이름(GOOG → GOOGL)은 지금 모델 B가 쓰는 modelA_full.csv와 같다(src/capstone/models/model_a/chronos2.py).
두 파일 모두 data/ 아래에 두고 커밋하지 않는다.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from capstone.models.model_a import chronos2 as c2  # noqa: E402

OUT_DIR = Path("data/processed/model_a")


def parse_args(argv=None):
    d = c2.Config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=d.pred_start, help="예측 시작 날짜")
    ap.add_argument("--end", default=d.pred_end, help="예측 끝 날짜")
    ap.add_argument("--tickers", default=",".join(d.tickers), help="쉼표로 구분 (구글은 GOOG로 받는다)")
    ap.add_argument("--ctx", type=int, default=d.ctx, help="과거 입력 길이(거래일)")
    ap.add_argument("--price-dir", help="yfinance가 실패할 때 읽을 {티커}.csv 폴더")
    ap.add_argument("--treasury-dir", help="재무부 금리 CSV 폴더(이름에 yield/treasury). 없으면 사이트에서 받는다")
    ap.add_argument("--no-macro", action="store_true", help="매크로 공변량을 쓰지 않는다(log 거래량만)")
    ap.add_argument("--device", default=d.device, help="auto, cpu, cuda")
    ap.add_argument("--out", default=str(OUT_DIR / "modelA_full.csv"), help="모델 B 입력 파일")
    ap.add_argument("--save-inputs", default=str(OUT_DIR / "modelA_inputs.parquet"), help="입력 저장 경로")
    ap.add_argument("--inputs", help="저장된 입력 파일. 주면 다운로드를 건너뛴다")
    return ap.parse_args(argv)


def make_config(args) -> c2.Config:
    return c2.Config(tickers=tuple(t.strip() for t in args.tickers.split(",") if t.strip()), ctx=args.ctx,
                     pred_start=args.start, pred_end=args.end, use_macro=not args.no_macro, device=args.device)


def prepare_inputs(args, cfg: c2.Config):
    """(종목별 입력 표, 공변량 열). --inputs면 저장된 입력을 읽고 기간을 확인, 아니면 받아서 저장한다."""
    if args.inputs:
        df = pd.read_parquet(args.inputs)
        missing = sorted(set(cfg.tickers) - set(df["ticker"]))
        if missing:
            raise ValueError(f"저장된 입력에 없는 종목: {missing}")
        data, cov_cols = c2.frame_to_panel(df[df["ticker"].isin(cfg.tickers)], use_macro=cfg.use_macro)
        data = {tk: data[tk] for tk in cfg.tickers}
        for note in c2.check_coverage(data, cfg):
            print("경고:", note)
        print("입력: 저장된 파일 사용 →", args.inputs)
        return data, cov_cols
    data, cov_cols = c2.load_inputs(cfg, treasury_dir=args.treasury_dir, price_dir=args.price_dir)
    path = Path(args.save_inputs)
    path.parent.mkdir(parents=True, exist_ok=True)
    c2.panel_to_frame(data).to_parquet(path, index=False)
    print("입력 저장:", path)
    return data, cov_cols


def main(argv=None):
    args = parse_args(argv)
    cfg = make_config(args)
    t0 = time.perf_counter()
    data, cov_cols = prepare_inputs(args, cfg)
    t_data = time.perf_counter() - t0
    print("공변량:", ", ".join(cov_cols))
    for tk, d in data.items():
        print(f"{tk}: {d.index[0].date()} ~ {d.index[-1].date()} ({len(d)}거래일)")

    t1 = time.perf_counter()
    pipeline = c2.load_pipeline(cfg)
    out = c2.predict(pipeline, data, cov_cols, cfg)
    t_pred = time.perf_counter() - t1

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"예측 시점: {len(out)}개 ({out['ticker'].nunique()}종목 × {out['date'].nunique()}거래일), "
          f"{out['date'].min()} ~ {out['date'].max()}, real_ret 결측 {int(out['real_ret'].isna().sum())}개")
    print(f"저장: {path}")
    print(f"시간: 입력 {t_data:.1f}초, Chronos-2(로드+예측) {t_pred:.1f}초")


if __name__ == "__main__":
    main()
