"""조건부 분석(src/capstone/eval/conditional.py)을 가짜 데이터로 검증한다.

1) 신호 없음: 실제 데이터처럼 '느린 흐름'(종목×기간 추세, fold 절편)만 섞은 가짜 패널을 여러 세트 만들어
   거짓 발견 비율을 잰다. 평균 차감 없음 / 블록 길이별로 비교해 기본 설정(차감 + 40일 블록)을 고른 근거를 남긴다.
2) 신호 심기: 한 종목에만 통하는 방법, 실적 발표 전 3일에만 통하는 방법을 심고 찾아내는지 본다.

    python scripts/validate_conditional_analysis.py            # 30세트, 약 1~2분
    python scripts/validate_conditional_analysis.py --n-null 5 # 빠른 확인
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from capstone.eval import conditional as ca  # noqa: E402

warnings.filterwarnings('ignore')


def null_rates(n_sets, B, block, demean, seed0=0):
    rows = []
    earn = ca.synthetic_earnings()
    for s in range(n_sets):
        df = ca.synthetic_panel(seed=seed0 + s)
        conds, _ = ca.build_conditions(df, earn)
        res = ca.run(df, conds, B=B, block=block, seed=s, demean=demean)
        R = res['main']; t = R[R['method'] != ca.A_NAME]
        H = res['heterogeneity']; h = H[H['method'] != ca.A_NAME]
        SW = res['switch'].dropna(subset=['vs_lo'])
        rows.append(dict(p05=(t['p'] < 0.05).mean(), any_q10=bool((t['q'] < 0.1).any()),
                         gap_p05=(h['p'] < 0.05).mean(),
                         switch_fp=((SW['vs_lo'] > 0) | (SW['vs_hi'] < 0)).mean()))
    return pd.DataFrame(rows).mean()


def planted(B, block, seed=123):
    df = ca.synthetic_panel(seed=seed)
    earn = ca.synthetic_earnings()
    conds, _ = ca.build_conditions(df, earn)
    pre = [c for c in conds if c[1].startswith('발표 전')][0][2]
    tk = (df['ticker'] == 'NVDA').values & df['is_test'].values
    m_pre, m_tk = 'news|m0', 'reddit|m1'
    sd = df.loc[df['is_test'], 'residual'].std()

    def z(v):
        v = np.nan_to_num(v.values if hasattr(v, 'values') else v)
        return v / v[df['is_test'].values].std()

    df.loc[pre, 'residual'] += 0.5 * sd * z(df['eps__' + m_pre])[pre]
    df.loc[tk, 'residual'] += 0.35 * sd * z(df['eps__' + m_tk])[tk]
    df['real_ret'] = df['pred_ret'] + df['residual']
    res = ca.run(df, conds, B=B, block=block)
    R = res['main']; H = res['heterogeneity']; SW = res['switch']
    a = R[(R['group'] == 'NVDA') & (R['method'] == m_tk)].iloc[0]
    b = R[(R['group'].str.startswith('발표 전')) & (R['method'] == m_pre)].iloc[0]
    g = H[(H['family'] == '종목') & (H['method'] == m_tk)].iloc[0]
    sw = SW[SW['rule'] == '종목별 선택'].iloc[0]
    return a, b, g, sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-null', type=int, default=30)
    ap.add_argument('--B', type=int, default=400)
    args = ap.parse_args()

    print(f'## 1. 신호 없음 — 가짜 패널 {args.n_null}세트, 부트스트랩 {args.B}회\n')
    print('| 설정 | 검정별 p<0.05 비율 (기준 0.05) | FDR q<0.1이 하나라도 나온 세트 비율 | 격차 검정 p<0.05 비율 | 조건별 선택 거짓 양성 |')
    print('|---|---|---|---|---|')
    for name, block, demean in [('평균 차감 없음, 블록 5일', 5, False), ('차감, 블록 5일', 5, True),
                                ('차감, 블록 20일', 20, True), ('차감, 블록 40일 (기본)', 40, True)]:
        r = null_rates(args.n_null, args.B, block, demean)
        print(f"| {name} | {r['p05']:.3f} | {r['any_q10']:.3f} | {r['gap_p05']:.3f} | {r['switch_fp']:.3f} |")

    print('\n## 2. 신호 심기 (차감, 블록 40일, 부트스트랩 2000회)\n')
    a, b, g, sw = planted(2000, 40)
    print(f"- NVDA에만 심은 신호: corr {a['corr']:+.3f} [{a['corr_lo']:+.3f}, {a['corr_hi']:+.3f}], q={a['q']:.3f}")
    print(f"  - 종목 간 격차 검정 p={g['p']:.4f}, q={g['q']:.3f}")
    print(f"  - 종목별 선택 vs 전체 최선(뒤 절반): {sw['vs_global']:+.4f} [{sw['vs_lo']:+.4f}, {sw['vs_hi']:+.4f}]")
    print(f"- 실적 발표 전 3일에만 심은 신호: corr {b['corr']:+.3f} [{b['corr_lo']:+.3f}, {b['corr_hi']:+.3f}], "
          f"q={b['q']:.3f}, n={b['n_rows']}")


if __name__ == '__main__':
    main()
