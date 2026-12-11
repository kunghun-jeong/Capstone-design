"""조건부 분석: 모델 B 텍스트 방법(16개)과 모델 A가 '어떤 조건에서' 통하는가.

입력: notebooks/modelB_embedding.ipynb의 '4-1' 셀이 저장한 preds_rowlevel_{RANGE}.parquet
      (day, ticker, real_ret, pred_ret, residual, [close], is_test, fold, n_news, n_reddit, eps__<소스>|<방법> ...)
      + 실적 발표일 표(ticker, date, timing[BMO/AMC/UNK])
실행: notebooks/conditional_analysis.ipynb, 검증: scripts/validate_conditional_analysis.py,
결과: reports/model_b_conditional_analysis.md

원칙
- 조건은 모두 t일 종가 시점에 알 수 있는 정보로만 정한다(실적 발표 예정일은 미리 공시됨,
  언급량 z는 당일을 뺀 과거 60거래일 기준 — AGENTS.md의 '평소 대비 편차' 규칙과 같음).
- 평가는 테스트 구간(walk-forward 바깥)만. 학습에 쓴 날은 보지 않는다.
- 지표는 '날짜 평균(횡단면)과 종목×fold 평균을 뺀 값'끼리의 상관. 종목 하나만 보는 조건에서도 쓸 수 있고,
  긴 추세(종목·기간 고정값)가 만드는 가짜 상관을 막는다. 공식 지표(날짜별 횡단면 IC)와 같은 '상대 예측' 관점이다.
- 신뢰구간은 날짜 단위 순환 블록 부트스트랩(블록 40거래일 ≈ 2개월, 보수적으로) + t분포(자유도 = 블록 수 − 1).
  가짜 데이터 검증(scripts/validate_conditional_analysis.py): 평균을 빼지 않으면 신호가 없어도 검정의 30%가
  p<0.05로 나온다. 빼면 약 6%로 기준(5%)에 가깝지만 꼬리가 살짝 두꺼워, 448개 검정 중 FDR q<0.1이 하나라도
  나오는 세트가 약 20%였다 — q<0.1 결과 하나는 재현을 확인하기 전까지 '후보'로 다룰 것.
- 조건×방법 조합이 수백 개라 우연히 걸리는 게 반드시 나온다 → BH-FDR(q)로 보정한 값을 본다.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as tdist

H = 3
SEMIS = ['NVDA', 'AMD', 'MU', 'TSM', 'AVGO', 'MRVL']
HYPER = ['MSFT', 'GOOGL', 'GOOG', 'AMZN', 'META']   # 팀 데이터는 GOOGL
A_NAME = 'A|Chronos-2'
METHOD_EN = {'FinBERT': 'FinBERT', '정의유사도[a]': 'DefSim[a]', '정의유사도[b]': 'DefSim[b]', '정의유사도[c]': 'DefSim[c]',
             'ε-centroid': 'ε-centroid', '임베딩+ridge': 'Emb+Ridge', '임베딩+mlp': 'Emb+MLP', 'Chronos-2': 'Chronos-2'}
SRC_EN = {'news': 'News', 'reddit': 'Reddit', 'news+reddit': 'News+Reddit', 'A': 'Model A'}


def en(method):
    s, m = method.split('|', 1)
    return f"{SRC_EN.get(s, s)} / {METHOD_EN.get(m, m)}"


# ----------------------------------------------------------------------------- 입력
def load_preds(path):
    df = pd.read_parquet(path)
    df['day'] = pd.to_datetime(df['day'])
    return df.sort_values(['day', 'ticker']).reset_index(drop=True)


def earnings_from_yfinance(tickers, limit=40):
    """yfinance의 과거·예정 실적 발표 시각. 시각이 장 시작(09:30 ET) 전이면 BMO, 아니면 AMC."""
    import yfinance as yf
    rows = []
    for t in tickers:
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=limit)
        except Exception as ex:  # 사이트 구조가 바뀌면 여기서 실패 → 수동 CSV로
            print('경고: 실적일을 못 받음', t, ex); continue
        if ed is None or len(ed) == 0:
            print('경고: 실적일 없음', t); continue
        for ts in ed.index:
            ts = pd.Timestamp(ts)
            if ts.tzinfo is not None:
                ts = ts.tz_convert('America/New_York').tz_localize(None)
            unk = ts.hour == 0 and ts.minute == 0
            timing = 'UNK' if unk else ('BMO' if ts.hour + ts.minute / 60 < 9.5 else 'AMC')
            rows.append((t, ts.normalize(), timing))
    return pd.DataFrame(rows, columns=['ticker', 'date', 'timing']).drop_duplicates(['ticker', 'date'])


def reaction_days(earn, days):
    """발표가 처음 종가에 반영되는 거래일 R. BMO면 발표일 당일, AMC면 다음 거래일.
    시각을 모르면 TSM은 BMO(대만 오전 발표), 나머지는 AMC로 둔다."""
    days = pd.DatetimeIndex(days)
    e = earn.copy()
    e['date'] = pd.to_datetime(e['date']).dt.normalize()
    e['timing_used'] = np.where(e['timing'].eq('UNK') | e['timing'].isna(),
                                np.where(e['ticker'].eq('TSM'), 'BMO', 'AMC'), e['timing'])
    e['r'] = [days.searchsorted(d, side='left' if t == 'BMO' else 'right') for d, t in zip(e['date'], e['timing_used'])]
    e = e[(e['r'] < len(days)) & (e['date'] >= days[0])].copy()
    e['reaction_day'] = days[e['r'].values]
    return e


# ----------------------------------------------------------------------------- 조건
def build_conditions(df, earn=None, z_thr=2.0, z_win=60):
    """[(family, group, row_mask, day_level)] — row_mask는 df 전체 행 기준."""
    days = pd.DatetimeIndex(np.sort(df['day'].unique()))
    di = days.get_indexer(df['day'])
    T = df['is_test'].values.astype(bool)
    conds = [('전체', '전체', T, True)]
    info = {}

    if earn is not None and len(earn):
        ev = reaction_days(earn, days)
        pre = np.zeros(len(df), bool); post = np.zeros(len(df), bool)
        for t, g in ev.groupby('ticker'):
            m = (df['ticker'] == t).values
            dist = di[m][:, None] - g['r'].values[None, :]          # t − R (거래일)
            pre[m] = ((dist >= -H) & (dist <= -1)).any(1)            # t→t+3 수익률이 발표 반응을 포함
            post[m] = ((dist >= 0) & (dist <= H - 1)).any(1)         # 발표가 이미 반영된 뒤 3일
        conds += [('실적', '발표 전 3일(수익률에 반응 포함)', T & pre, False),
                  ('실적', '발표 후 3일', T & post, False),
                  ('실적', '그 외', T & ~pre & ~post, False)]
        info['events'] = ev

    for col, fam in [('n_news', '뉴스 언급량'), ('n_reddit', 'Reddit 언급량')]:
        x = np.log1p(df[col].astype(float))
        g = x.groupby(df['ticker'])
        mu = g.transform(lambda s: s.shift(1).rolling(z_win, min_periods=20).mean())
        sd = g.transform(lambda s: s.shift(1).rolling(z_win, min_periods=20).std())
        z = ((x - mu) / sd.where(sd > 0)).values
        info[f'z_{col}'] = z
        conds += [(fam, f'급증(z≥{z_thr:g})', T & (z >= z_thr), False),
                  (fam, '평소', T & (z < z_thr), False)]

    tk = df['ticker'].values
    order = [t for t in SEMIS + HYPER if (tk == t).any()] + sorted(set(tk) - set(SEMIS + HYPER))
    if set(tk) - set(SEMIS + HYPER):
        print('경고: 종목군 목록에 없는 종목 → 하이퍼스케일러로 분류:', sorted(set(tk) - set(SEMIS + HYPER)))
    conds += [('종목군', '반도체', T & np.isin(tk, SEMIS), False),
              ('종목군', '하이퍼스케일러', T & ~np.isin(tk, SEMIS), False)]
    for t in order:
        conds.append(('종목', t, T & (tk == t), False))

    yr = df['day'].dt.year.values
    for y in sorted(np.unique(yr[T])):
        conds.append(('연도', str(y), T & (yr == y), True))

    if 'close' in df.columns:
        px = df.pivot(index='day', columns='ticker', values='close').sort_index()
        vol = np.log(px).diff().mean(axis=1).rolling(20, min_periods=20).std()   # 동일가중 10종목, t일 종가까지
        v = vol.reindex(df['day']).values
        test_days = np.sort(df.loc[T, 'day'].unique())
        q1, q2 = np.nanquantile(vol.reindex(test_days).values, [1 / 3, 2 / 3])
        info['vol_cut'] = (q1, q2)
        conds += [('시장 변동성', '낮음', T & (v <= q1), True),
                  ('시장 변동성', '중간', T & (v > q1) & (v <= q2), True),
                  ('시장 변동성', '높음', T & (v > q2), True)]
    return conds, info


# ----------------------------------------------------------------------------- 통계 도구
K = 8  # n, Σp, Σe, Σp², Σe², Σpe, 방향 적중 수, p≠0 수


def _winsor(v, mask, q=0.01):
    ref = v[mask & np.isfinite(v) & (v != 0)]
    if len(ref) < 20:
        return v
    lo, hi = np.quantile(ref, [q, 1 - q])
    return np.where(v == 0, 0.0, np.clip(v, lo, hi))


def _demean(v, T, day, key):
    """테스트 행에서 (1) 날짜 평균(10종목 횡단면)을 빼고 (2) 종목×fold 평균을 뺀다.
    안 빼면 '한 종목이 한 기간 내내 올랐다'·'fold마다 모델 절편이 다르다' 같은 느린 흐름 몇 개가
    상관을 만들어, 날짜 블록 부트스트랩이 못 잡는 가짜 유의성이 생긴다(가짜 데이터로 확인)."""
    x = pd.Series(np.where(T, v, np.nan))
    x = x - x.groupby(day).transform('mean')
    x = x - x.groupby(key).transform('mean')
    return x.values


def _day_sums(mask, p, e, d_idx, D, p_raw=None):
    p_raw = p if p_raw is None else p_raw
    w = mask & np.isfinite(p) & np.isfinite(e)
    b = lambda v: np.bincount(d_idx[w], weights=np.nan_to_num(v[w]), minlength=D)
    nz = (p_raw != 0).astype(float)
    hit = ((np.sign(p) == np.sign(e)) & (p_raw != 0)).astype(float)
    return np.stack([np.bincount(d_idx[w], minlength=D).astype(float), b(p), b(e), b(p * p), b(e * e), b(p * e), b(hit), b(nz)], -1)


def _from_sums(S):
    n, sx, sy, sxx, syy, sxy, hit, nz = np.moveaxis(S, -1, 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        vx, vy = n * sxx - sx ** 2, n * syy - sy ** 2
        corr = np.where((vx > 0) & (vy > 0), (n * sxy - sx * sy) / np.sqrt(np.abs(vx * vy)), np.nan)
        skill = np.where(syy > 0, (2 * sxy - sxx) / syy, np.nan)   # 1 − SSE(ε−ε̂)/SSE(ε): A 단독 대비 제곱오차 감소율
        hitr = np.where(nz > 0, hit / nz, np.nan)
    return corr, skill, hitr


def boot_counts(D, B=2000, block=5, seed=0):
    """순환 블록 부트스트랩: 각 반복에서 날짜 d가 몇 번 뽑혔는지 (B×D)."""
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(D / block))
    st = rng.integers(0, D, (B, nb))
    idx = ((st[:, :, None] + np.arange(block)) % D).reshape(B, -1)[:, :D]
    C = np.zeros((B, D), np.float32)
    np.add.at(C, (np.repeat(np.arange(B), D), idx.ravel()), 1)
    return C


def _tci(boot, est, nb):
    """부트스트랩 표준오차 + 자유도 (블록 수−1)의 t분포로 95% 구간과 p값.
    퍼센타일 방식보다 조금 보수적이다(가짜 데이터에서 퍼센타일 p는 5% 기준에 7~8%가 걸렸다)."""
    b = boot[np.isfinite(boot)]
    if len(b) < 50 or not np.isfinite(est):
        return np.nan, np.nan, np.nan
    se = b.std(ddof=1); q = tdist.ppf(0.975, nb - 1)
    p = float(2 * tdist.sf(abs(est) / se, nb - 1)) if se > 0 else np.nan
    return est - q * se, est + q * se, p


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = np.isfinite(p)
    if ok.sum() == 0:
        return q
    ps = p[ok]; o = np.argsort(ps); m = len(ps)
    r = ps[o] * m / np.arange(1, m + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    qq = np.empty(m); qq[o] = np.minimum(r, 1); q[ok] = qq
    return q


def _rank_ic(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


# ----------------------------------------------------------------------------- 본 분석
def run(df, conds, B=2000, block=40, seed=0, demean=True):
    """조건×방법마다 상관·95% 구간·p·q, 조건 간 격차 검정, 반반 안정성 점검을 계산한다.
    demean=False는 비교용(평균을 빼지 않은 단순 상관) — 검증 스크립트에서 왜 빼야 하는지 보여 줄 때만 쓴다."""
    T = df['is_test'].values.astype(bool)
    test_days = np.sort(df.loc[T, 'day'].unique()); D = len(test_days)
    d_idx = np.full(len(df), -1); d_idx[T] = pd.DatetimeIndex(test_days).get_indexer(df.loc[T, 'day'])
    d_idx_safe = np.where(d_idx < 0, 0, d_idx)

    text = [c[5:] for c in df.columns if c.startswith('eps__')]
    eps = {m: df['eps__' + m].values.astype(float) for m in text}
    if 'fold' in df.columns and (df.loc[T, 'fold'] >= 0).all():
        fold = df['fold'].values
    else:  # fold 정보가 없으면 테스트 구간을 5등분
        fold = np.where(d_idx >= 0, np.minimum(d_idx * 5 // D, 4), -1)
    day = df['day'].values; key = df['ticker'].astype(str).values + '|' + fold.astype(str)
    if demean:
        dm = lambda v: _demean(_winsor(v, T), T, day, key)
    else:
        dm = lambda v: np.where(T, _winsor(v, T), np.nan)
    e_res = dm(df['residual'].values.astype(float))
    e_real = dm(df['real_ret'].values.astype(float))
    methods = [A_NAME] + text
    pa_raw = df['pred_ret'].values.astype(float)
    P = {A_NAME: (dm(pa_raw), e_real, pa_raw)}
    for m in text:
        P[m] = (dm(eps[m]), e_res, eps[m])

    # 행 단위 조건: (조건 + 텍스트 있는 칸만) 그룹을 하나 더 둔다 — 텍스트가 없는 칸은 모든 방법이 ε̂=0이라 효과가 희석되기 때문
    groups = conds + [('텍스트 있는 칸', '해당 방법의 ε̂≠0', T, False)]
    G, M = len(groups), len(methods)
    S = np.zeros((D, G, M, K))
    for gi, (fam, grp, mask, _) in enumerate(groups):
        for mi, m in enumerate(methods):
            p, e, p_raw = P[m]
            mk = mask & (d_idx >= 0)
            if fam == '텍스트 있는 칸':
                mk = mk & (p_raw != 0) if m != A_NAME else mk & False
            S[:, gi, mi] = _day_sums(mk, p, e, d_idx_safe, D, p_raw)

    C = boot_counts(D, B, block, seed); nb = int(np.ceil(D / block))
    Sb = (C @ S.reshape(D, -1)).reshape(B, G, M, K)
    corr, skill, hitr = _from_sums(S.sum(0))
    corr_b, skill_b, hit_b = _from_sums(Sb)

    rows = []
    for gi, (fam, grp, mask, dl) in enumerate(groups):
        for mi, m in enumerate(methods):
            n = S[:, gi, mi, 0].sum()
            if n == 0:
                continue
            lo, hi, p = _tci(corr_b[:, gi, mi], corr[gi, mi], nb)
            hlo, hhi, _ = _tci(hit_b[:, gi, mi], hitr[gi, mi], nb)
            rows.append(dict(family=fam, group=grp, method=m, method_en=en(m), n_rows=int(n),
                             n_days=int((S[:, gi, mi, 0] > 0).sum()), coverage=S[:, gi, mi, 7].sum() / n,
                             corr=corr[gi, mi], corr_lo=lo, corr_hi=hi, p=p, hit=hitr[gi, mi], hit_lo=hlo, hit_hi=hhi))
    R = pd.DataFrame(rows)
    txt = R['method'] != A_NAME
    R.loc[txt, 'q'] = bh(R.loc[txt, 'p'].values)       # 텍스트 방법 전체(조건×방법)를 한 묶음으로 보정
    R['ci_width'] = R['corr_hi'] - R['corr_lo']

    # 조건 사이 성능 격차 검정 — '공정성' 논문의 하위집단 격차 분석에 해당.
    # 격차 통계량 Q를, 격차가 없을 때(중심화한 부트스트랩) 나오는 Q 분포와 비교한다.
    hrows = []
    fams = [f for f in dict.fromkeys(g[0] for g in groups) if f not in ('전체', '텍스트 있는 칸')]
    for fam in fams:
        gis = [i for i, g in enumerate(groups) if g[0] == fam]
        if len(gis) < 2:
            continue
        for mi, m in enumerate(methods):
            th = corr[gis, mi]; bt = corr_b[:, gis, mi]
            keep = np.isfinite(th) & (np.isnan(bt).mean(0) < 0.05)
            if keep.sum() < 2:
                continue
            th, bt = th[keep], bt[:, keep]
            bt = bt[np.isfinite(bt).all(1)]
            k = len(th); w = 1 / np.var(bt, axis=0, ddof=1)
            Q0 = float(np.sum(w * (th - np.sum(w * th) / w.sum()) ** 2))       # 정밀도 가중 분산(Cochran Q 꼴)
            dv = bt - th                                                       # 중심화한 부트스트랩 = '격차가 없을 때'의 흔들림
            Qb = np.sum(w * (dv - (dv @ w / w.sum())[:, None]) ** 2, axis=1)
            hrows.append(dict(family=fam, method=m, method_en=en(m), k=k, spread=float(th.max() - th.min()),
                              best=[groups[i][1] for i in np.array(gis)[keep]][int(np.argmax(th))],
                              Q=Q0, p=float((1 + (Qb >= Q0).sum()) / (1 + len(Qb)))))
    HET = pd.DataFrame(hrows)
    if len(HET):
        tt = HET['method'] != A_NAME
        HET.loc[tt, 'q'] = bh(HET.loc[tt, 'p'].values)

    STAB, SW = stability(df, groups, methods, text, S, eps, d_idx, D, P, dm, B, block, seed)
    return dict(main=R, heterogeneity=HET, stability=STAB, switch=SW,
                meta=dict(D=D, B=B, n_text_tests=int(txt.sum()), test_start=str(pd.Timestamp(test_days[0]).date()),
                          test_end=str(pd.Timestamp(test_days[-1]).date())))


def stability(df, groups, methods, text, S, eps, d_idx, D, P, dm, B, block, seed):
    """2번(동적 앙상블)으로 넘어갈지 정하는 점검.
    테스트 앞 절반에서 '조건별 최선 방법'을 고르고, 뒤 절반에서 그 선택이 '전체 최선 하나'보다 나은지 본다.
    조건별로 잘하는 방법이 진짜 따로 있다면 앞에서 고른 게 뒤에서도 이겨야 한다."""
    half = D // 2
    ti = [methods.index(m) for m in text]
    c1, _, _ = _from_sums(S[:half].sum(0)); c2, _, _ = _from_sums(S[half:].sum(0))
    c1, c2 = c1[:, ti], c2[:, ti]
    g_all = [i for i, g in enumerate(groups) if g[0] == '전체'][0]
    glob = int(np.nanargmax(c1[g_all]))
    rows = []
    fams = ['실적', '뉴스 언급량', 'Reddit 언급량', '종목군', '종목', '시장 변동성']
    for gi, (fam, grp, mask, dl) in enumerate(groups):
        if fam not in fams or not np.isfinite(c1[gi]).any() or not np.isfinite(c2[gi]).any():
            continue
        loc = int(np.nanargmax(c1[gi]))
        ok = np.isfinite(c1[gi]) & np.isfinite(c2[gi])
        rows.append(dict(family=fam, group=grp, chosen_in_half1=text[loc], global_choice=text[glob],
                         half2_chosen=c2[gi, loc], half2_global=c2[gi, glob], gain=c2[gi, loc] - c2[gi, glob],
                         hindsight_gain=np.nanmax(c2[gi]) - c2[gi, glob],
                         rank_agreement=_rank_ic(c1[gi][ok], c2[gi][ok])))
    STAB = pd.DataFrame(rows, columns=['family', 'group', 'chosen_in_half1', 'global_choice', 'half2_chosen',
                                       'half2_global', 'gain', 'hindsight_gain', 'rank_agreement'])

    # 조건별 선택 규칙을 실제 예측 하나로 합쳐, 뒤 절반 전체에서 '전체 최선 하나'와 비교
    T = df['is_test'].values.astype(bool)
    h2 = T & (d_idx >= half)
    d2 = np.where(h2, d_idx - half, 0); D2 = D - half
    C2 = boot_counts(D2, B, block, seed + 1); nb2 = int(np.ceil(D2 / block))
    e_dm = P[text[0]][1]

    def score(pred_raw):
        p = dm(pred_raw)
        Ss = _day_sums(h2, p, e_dm, d2, D2, pred_raw)
        c, _, _ = _from_sums(Ss.sum(0)); cb, _, _ = _from_sums(C2 @ Ss)
        lo, hi, pv = _tci(cb, c, nb2)
        return c, lo, hi, cb

    srows = []
    base = np.nan_to_num(eps[text[glob]])
    c0, lo, hi, cb0 = score(base)
    srows.append(dict(rule='전체 최선 하나(앞 절반 기준)', detail=text[glob], corr=c0, lo=lo, hi=hi))
    for fam in fams:
        sub = STAB[STAB['family'] == fam]
        if len(sub) < 2:
            continue
        pred = base.copy()
        for _, r in sub.iterrows():
            mask = [g for g in groups if g[0] == fam and g[1] == r['group']][0][2]
            pred[mask] = np.nan_to_num(eps[r['chosen_in_half1']])[mask]
        c, lo, hi, cb = score(pred)
        dlo, dhi, dp = _tci(cb - cb0, c - c0, nb2)              # 같은 부트스트랩 표본에서 짝지어 비교
        srows.append(dict(rule=f'{fam}별 선택', detail=', '.join(f"{a}→{b}" for a, b in zip(sub['group'], sub['chosen_in_half1'])),
                          corr=c, lo=lo, hi=hi, vs_global=c - c0, vs_lo=dlo, vs_hi=dhi, vs_p=dp))
    return STAB, pd.DataFrame(srows)


# ----------------------------------------------------------------------------- 그림
BLUE, RED, MID = '#257de0', '#ec4647', '#efefef'
GROUP_EN = {'전체': 'All', '발표 전 3일(수익률에 반응 포함)': 'Earnings: 3d before', '발표 후 3일': 'Earnings: 3d after', '그 외': 'Earnings: other',
            '반도체': 'Semis', '하이퍼스케일러': 'Hyperscalers', '낮음': 'Mkt vol: low', '중간': 'Mkt vol: mid', '높음': 'Mkt vol: high',
            '해당 방법의 ε̂≠0': 'Rows with text'}
FAM_EN = {'뉴스 언급량': 'News volume', 'Reddit 언급량': 'Reddit volume'}


def group_en(fam, grp):
    if fam in FAM_EN:
        return f"{FAM_EN[fam]}: {'spike' if grp.startswith('급증') else 'normal'}"
    if fam == '연도':
        return f'Year {grp}'
    return GROUP_EN.get(grp, grp)


def plot_heatmap(R, path, q_thr=0.10, cap=0.15):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    R = R.copy()
    order_g = list(dict.fromkeys(zip(R['family'], R['group'])))
    order_m = [A_NAME] + [m for m in dict.fromkeys(R['method']) if m != A_NAME]
    Mx = np.full((len(order_g), len(order_m)), np.nan); Q = np.full_like(Mx, np.nan); Pp = np.full_like(Mx, np.nan)
    for _, r in R.iterrows():
        i = order_g.index((r['family'], r['group'])); j = order_m.index(r['method'])
        Mx[i, j] = r['corr']; Q[i, j] = r.get('q', np.nan); Pp[i, j] = r['p']
    cmap = LinearSegmentedColormap.from_list('div', [BLUE, MID, RED])
    vmax = min(cap, np.nanmax(np.abs(Mx))) if np.isfinite(Mx).any() else cap
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(order_m), 1.2 + 0.32 * len(order_g)))
    im = ax.imshow(Mx, cmap=cmap, vmin=-vmax, vmax=vmax, aspect='auto')
    for i in range(len(order_g)):
        for j in range(len(order_m)):
            mark = '★' if (np.isfinite(Q[i, j]) and Q[i, j] < q_thr) else ('·' if (np.isfinite(Pp[i, j]) and Pp[i, j] < 0.05) else '')
            if mark:
                ax.text(j, i, mark, ha='center', va='center', fontsize=10, color='#191919')
    ax.axvline(0.5, color='white', lw=3)
    prev = None
    for i, (f, _) in enumerate(order_g):
        if prev is not None and f != prev:
            ax.axhline(i - 0.5, color='white', lw=2)
        prev = f
    ax.set_xticks(range(len(order_m))); ax.set_xticklabels([en(m) for m in order_m], rotation=60, ha='right', fontsize=8)
    ax.set_yticks(range(len(order_g))); ax.set_yticklabels([group_en(f, g) for f, g in order_g], fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label('corr(prediction, target)', fontsize=8); cb.ax.tick_params(labelsize=7)
    ax.set_title('Correlation by condition (test period). Model A: pred vs 3d return; text methods: ε̂ vs ε', fontsize=9, loc='left')
    fig.text(0.01, 0.005, f'★ FDR q<{q_thr:g} across all text tests   · p<0.05 uncorrected   (date- and ticker×fold-demeaned, 1%/99% winsorized, 40-day block bootstrap)',
             fontsize=7, color='#666666')
    fig.tight_layout(); fig.savefig(path, dpi=160, bbox_inches='tight'); plt.close(fig)


def plot_forest(R, path, methods):
    import matplotlib.pyplot as plt
    sub = R[R['family'] == '종목']
    tick = list(dict.fromkeys(sub['group']))
    fig, axes = plt.subplots(1, len(methods), figsize=(3.3 * len(methods), 0.32 * len(tick) + 1.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        s = sub[sub['method'] == m].set_index('group').reindex(tick)
        y = np.arange(len(tick))
        ax.hlines(y, s['corr_lo'], s['corr_hi'], color='#9c9c9c', lw=2)
        ax.plot(s['corr'], y, 'o', color=BLUE, ms=6)
        ax.axvline(0, color='#666666', lw=0.8)
        allv = R[(R['family'] == '전체') & (R['method'] == m)]['corr']
        if len(allv):
            ax.axvline(float(allv.iloc[0]), color=BLUE, lw=0.8, ls='--')
        ax.set_title(en(m), fontsize=9, loc='left'); ax.tick_params(labelsize=8)
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
        ax.set_xlabel('corr with 95% CI', fontsize=8)
    axes[0].set_yticks(np.arange(len(tick))); axes[0].set_yticklabels(tick); axes[0].invert_yaxis()
    fig.suptitle('Per-ticker correlation (test period). Dashed line = all tickers pooled', fontsize=9, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(path, dpi=160, bbox_inches='tight'); plt.close(fig)


def summarize(res, q_thr=0.10):
    R, HET, ST, SW = res['main'], res['heterogeneity'], res['stability'], res['switch']
    txt = R[R['method'] != A_NAME]
    lines = [f"테스트 구간 {res['meta']['test_start']} ~ {res['meta']['test_end']} ({res['meta']['D']}거래일), 부트스트랩 {res['meta']['B']}회",
             f"텍스트 방법 검정 {len(txt)}개 중 p<0.05: {int((txt['p'] < 0.05).sum())}개 (우연이라면 약 {0.05 * len(txt):.0f}개 기대), "
             f"FDR q<{q_thr:g}: {int((txt['q'] < q_thr).sum())}개"]
    sig = txt[txt['q'] < q_thr].sort_values('q')
    for _, r in sig.head(10).iterrows():
        lines.append(f"  · [{r['family']}/{r['group']}] {r['method']}: corr {r['corr']:+.3f} [{r['corr_lo']:+.3f}, {r['corr_hi']:+.3f}], q={r['q']:.3f}, n={r['n_rows']}")
    w = txt.groupby('family')['ci_width'].median()
    lines.append('조건별 95% 구간 폭 중앙값(이보다 작은 효과는 구별 불가): ' + ', '.join(f"{k} ±{v / 2:.3f}" for k, v in w.items()))
    if len(HET):
        h = HET[(HET['method'] != A_NAME) & (HET['q'] < q_thr)]
        lines.append(f"조건 간 격차 검정(텍스트) {int((HET['method'] != A_NAME).sum())}개 중 q<{q_thr:g}: {len(h)}개")
        for _, r in h.sort_values('q').head(8).iterrows():
            lines.append(f"  · {r['family']} / {r['method']}: 최고 '{r['best']}', 격차 {r['spread']:.3f}, p={r['p']:.4f}, q={r['q']:.3f}")
        ha = HET[HET['method'] == A_NAME]
        for _, r in ha.iterrows():
            lines.append(f"  · 모델 A {r['family']} 격차: 최고 '{r['best']}', 격차 {r['spread']:.3f}, p={r['p']:.4f}")
    if len(ST):
        fs = ST.groupby('family').agg(gain=('gain', 'mean'), hindsight=('hindsight_gain', 'mean'), agree=('rank_agreement', 'mean'))
        lines.append('조건별 방법 선택의 안정성(앞 절반에서 고르고 뒤 절반에서 평가):')
        for k, r in fs.iterrows():
            lines.append(f"  · {k}: 실제 이득 {r['gain']:+.3f} (사후에 고르면 {r['hindsight']:+.3f}), 앞·뒤 순위 일치 {r['agree']:+.2f}")
    if len(SW):
        for _, r in SW.iterrows():
            extra = '' if pd.isna(r.get('vs_global', np.nan)) else f" | 전체 최선 대비 {r['vs_global']:+.4f} [{r['vs_lo']:+.4f}, {r['vs_hi']:+.4f}]"
            lines.append(f"  뒤 절반 corr — {r['rule']}: {r['corr']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]{extra}")
    return '\n'.join(lines)


def slow_share(df):
    """예측·정답의 변동 중 '종목×fold 평균'(느린 흐름)이 차지하는 비율. 날짜 평균을 뺀 뒤 계산.
    이 비율이 크면 그 방법의 예측은 사실상 '이 기간엔 이 종목'이라는 고정값이고, 공식 IC(블록 5일 구간)는
    그만큼 실제보다 확실해 보일 수 있다."""
    T = df['is_test'].values.astype(bool)
    fold = df['fold'].values if 'fold' in df.columns else np.zeros(len(df), int)
    key = df['ticker'].astype(str).values + '|' + fold.astype(str)
    cols = ['residual'] + [c for c in df.columns if c.startswith('eps__')]
    rows = []
    for c in cols:
        x = pd.Series(np.where(T, df[c].values.astype(float), np.nan))
        x = x - x.groupby(df['day'].values).transform('mean')
        slow = x.groupby(key).transform('mean')
        v = np.nanvar(x.values)
        rows.append(dict(series='ε (정답)' if c == 'residual' else c[5:], slow_share=np.nanvar(slow.values) / v if v > 0 else np.nan))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 가짜 데이터 (테스트·검증용)
def synthetic_panel(n_days=1442, tickers=None, n_methods=16, seed=0, slow=True, zero_frac=0.3,
                    test_start=0.4, n_folds=5):
    """실제 preds_rowlevel 파일과 같은 모양의 가짜 패널. 신호는 없다(필요하면 부르는 쪽에서 심는다).

    slow=True면 실제 데이터에서 본 '느린 흐름'을 흉내 낸다:
    정답 ε에는 종목×기간 추세를, ε̂에는 fold 절편과 종목×fold 수준을 섞는다.
    fold는 모델 B 노트북과 같은 규칙(앞 40%는 학습만, 나머지를 5등분해 테스트)으로 나눈다.
    """
    rng = np.random.default_rng(seed)
    tickers = list(tickers or (SEMIS + ['MSFT', 'GOOGL', 'AMZN', 'META']))
    D, K = n_days, len(tickers)
    days = pd.bdate_range('2021-01-04', periods=D)
    edges = np.linspace(int(D * test_start), D, n_folds + 1).astype(int)
    fold_d = np.full(D, -1)
    for k in range(n_folds):
        fold_d[edges[k]:edges[k + 1]] = k
    period = fold_d + 1                                                      # 학습 구간 = 0

    def ovl(x):                                                              # 3거래일 수익률 겹침
        return x + np.roll(x, 1, 0) + np.roll(x, 2, 0)

    mkt_d = rng.normal(0, .01, (D, 1))
    idio_d = rng.standard_t(4, (D, K)) * .012
    eps = ovl(mkt_d) + ovl(idio_d)
    if slow:
        eps = eps + rng.normal(0, .01, (K, n_folds + 1))[:, period].T
    close = 100 * np.exp(np.cumsum(0.8 * mkt_d + idio_d * 0.5, axis=0))
    pred = rng.normal(0, .004, (D, K))
    base_n = rng.gamma(2, 1.5, (D, K)); spike = rng.random((D, K)) < 0.04
    n_news = rng.poisson(base_n * (1 + 4 * spike))
    n_red = rng.poisson(2.5 * base_n * (1 + 4 * (rng.random((D, K)) < 0.04)))
    df = pd.DataFrame({'day': np.repeat(days, K), 'ticker': np.tile(tickers, D),
                       'real_ret': (pred + eps).ravel(), 'pred_ret': pred.ravel(), 'residual': eps.ravel(),
                       'close': close.ravel(), 'fold': np.repeat(fold_d, K),
                       'n_news': n_news.ravel(), 'n_reddit': n_red.ravel()})
    df['is_test'] = df['fold'] >= 0
    for k in range(n_methods):
        ar = np.zeros((D, K)); z = rng.normal(size=(D, K))
        for d in range(1, D):
            ar[d] = 0.5 * ar[d - 1] + z[d]
        v = ar
        if slow:
            v = v + rng.normal(0, 1, n_folds + 1)[period][:, None] + 2 * rng.normal(0, 1, (K, n_folds + 1))[:, period].T
        v = 0.001 * v.ravel()
        v[rng.random(D * K) < zero_frac] = 0.0
        v[~df['is_test'].values] = np.nan
        df[f"eps__{['news', 'reddit'][k % 2]}|m{k}"] = v
    return df.sort_values(['day', 'ticker']).reset_index(drop=True)


def synthetic_earnings(tickers=None, years=range(2021, 2027), seed=0):
    """분기마다 하나씩 가짜 실적 발표일. TSM은 BMO, 나머지는 AMC."""
    rng = np.random.default_rng(seed)
    tickers = list(tickers or (SEMIS + ['MSFT', 'GOOGL', 'AMZN', 'META']))
    rows = []
    for t in tickers:
        for y in years:
            for m, d in [(1, 28), (4, 27), (7, 26), (10, 25)]:
                rows.append((t, pd.Timestamp(y, m, d) + pd.Timedelta(days=int(rng.integers(-3, 4))),
                             'BMO' if t == 'TSM' else 'AMC'))
    return pd.DataFrame(rows, columns=['ticker', 'date', 'timing'])
