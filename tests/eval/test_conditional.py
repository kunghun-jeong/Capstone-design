import numpy as np
import pandas as pd
import pytest

from capstone.eval import conditional as ca


def test_reaction_day_bmo_same_day_amc_next_day():
    days = pd.bdate_range('2024-01-01', periods=10)
    earn = pd.DataFrame({'ticker': ['NVDA', 'MSFT', 'TSM', 'AMD'],
                         'date': [days[2], days[2], days[2], days[2]],
                         'timing': ['AMC', 'BMO', 'UNK', 'UNK']})
    ev = ca.reaction_days(earn, days).set_index('ticker')
    assert ev.loc['NVDA', 'reaction_day'] == days[3]   # 장 마감 후 → 다음 거래일 종가에 반영
    assert ev.loc['MSFT', 'reaction_day'] == days[2]   # 장 시작 전 → 당일
    assert ev.loc['TSM', 'reaction_day'] == days[2]    # 시각 미상: TSM은 BMO로
    assert ev.loc['AMD', 'reaction_day'] == days[3]    # 시각 미상: 나머지는 AMC로


def test_earnings_windows_cover_three_days_before_and_after():
    df = ca.synthetic_panel(n_days=60, test_start=0.0, n_methods=2, seed=0)
    days = np.sort(df['day'].unique())
    earn = pd.DataFrame({'ticker': ['NVDA'], 'date': [days[30]], 'timing': ['BMO']})   # R = days[30]
    conds, _ = ca.build_conditions(df, earn)
    get = {g: m for f, g, m, _ in conds if f == '실적'}
    pre = get['발표 전 3일(수익률에 반응 포함)']; post = get['발표 후 3일']
    nv = df['ticker'] == 'NVDA'
    assert sorted(df.loc[pre & nv, 'day']) == list(days[27:30])   # t→t+3 수익률이 R을 포함하는 t
    assert sorted(df.loc[post & nv, 'day']) == list(days[30:33])
    assert not (pre & ~nv).any()


def test_mention_spike_baseline_excludes_today():
    df = ca.synthetic_panel(n_days=120, test_start=0.0, n_methods=1, seed=0)
    df['n_news'] = 5
    idx = df.index[(df['ticker'] == 'AMD') & (df['day'] == df['day'].unique()[100])]
    df.loc[idx, 'n_news'] = 500
    _, info = ca.build_conditions(df, None)
    z = info['z_n_news']
    # 평소 값이 일정해서 표준편차가 0 → z는 정의되지 않고(NaN), 급증 당일 값이 기준선에 섞이지 않아야 한다
    nxt = df.index[(df['ticker'] == 'AMD') & (df['day'] == df['day'].unique()[101])]
    assert np.isnan(z[idx]).all()
    assert np.isfinite(z[nxt]).all() and (z[nxt] < 0).all()   # 다음 날은 급증을 기준선에 포함 → 평소값이 낮게 보임


def test_bh_matches_hand_computation():
    q = ca.bh([0.01, 0.04, 0.03, 0.2])
    np.testing.assert_allclose(q, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2])


def _slow_only_panel():
    """ε̂이 정답 ε의 '종목×fold 평균'만 따라가고 날마다의 정보는 없는 패널."""
    df = ca.synthetic_panel(seed=1, n_methods=2)
    t = df['is_test']
    key = df['ticker'] + '|' + df['fold'].astype(str)
    slow = df.loc[t, 'residual'].groupby(key[t]).transform('mean')
    rng = np.random.default_rng(0)
    col = 'eps__news|m0'
    df[col] = np.nan
    df.loc[t, col] = slow.values + rng.normal(0, 1e-4, t.sum())
    return df, col


def test_demeaning_removes_slow_trend_false_signal():
    df, col = _slow_only_panel()
    conds = [c for c in ca.build_conditions(df, None)[0] if c[0] == '전체']
    raw = ca.run(df, conds, B=400, demean=False)['main']
    dm = ca.run(df, conds, B=400, demean=True)['main']
    m = col[len('eps__'):]
    r = raw[(raw['method'] == m) & (raw['family'] == '전체')].iloc[0]
    d = dm[(dm['method'] == m) & (dm['family'] == '전체')].iloc[0]
    assert r['corr'] > 0.1 and r['p'] < 0.01         # 차감 없이 보면 '유의한 신호'처럼 보인다
    assert abs(d['corr']) < 0.05 and d['p'] > 0.05   # 차감하면 사라진다
    share = ca.slow_share(df).set_index('series')['slow_share']
    assert share[m] > 0.9 and share['ε (정답)'] < 0.5


def test_planted_ticker_signal_is_found():
    df = ca.synthetic_panel(seed=2)
    m = 'reddit|m1'
    nv = (df['ticker'] == 'NVDA').values & df['is_test'].values
    v = np.nan_to_num(df['eps__' + m].values)
    sd = df.loc[df['is_test'], 'residual'].std()
    df.loc[nv, 'residual'] += 0.6 * sd * (v / v[df['is_test'].values].std())[nv]
    df['real_ret'] = df['pred_ret'] + df['residual']
    conds, _ = ca.build_conditions(df, ca.synthetic_earnings())
    res = ca.run(df, conds, B=600)
    R = res['main']
    hit = R[(R['group'] == 'NVDA') & (R['method'] == m)].iloc[0]
    assert hit['q'] < 0.1 and hit['corr_lo'] > 0
    gap = res['heterogeneity'].set_index(['family', 'method']).loc[('종목', m)]
    assert gap['p'] < 0.05 and gap['best'] == 'NVDA'
    others = R[(R['family'] == '종목') & (R['group'] != 'NVDA') & (R['method'] == m)]
    assert (others['q'] > 0.1).all()


def test_outputs_have_expected_shape():
    df = ca.synthetic_panel(seed=3)
    conds, _ = ca.build_conditions(df, ca.synthetic_earnings())
    res = ca.run(df, conds, B=200)
    R = res['main']
    n_text = sum(c.startswith('eps__') for c in df.columns)
    n_groups = len(conds) + 1                              # + '텍스트 있는 칸'
    assert (R['method'] != ca.A_NAME).sum() == n_text * n_groups
    assert R.loc[R['method'] != ca.A_NAME, 'q'].notna().all()
    assert set(res['switch']['rule']).issuperset({'전체 최선 하나(앞 절반 기준)', '종목별 선택'})
    assert 'summary' not in res and ca.summarize(res).startswith('테스트 구간')


def test_plots_write_files(tmp_path):
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    df = ca.synthetic_panel(seed=4, n_methods=4)
    conds, _ = ca.build_conditions(df, None)
    R = ca.run(df, conds, B=100)['main']
    ca.plot_heatmap(R, tmp_path / 'h.png')
    ca.plot_forest(R, tmp_path / 'f.png', [ca.A_NAME, 'news|m0'])
    assert (tmp_path / 'h.png').stat().st_size > 0 and (tmp_path / 'f.png').stat().st_size > 0
