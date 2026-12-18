import numpy as np
import pandas as pd
import pytest

from capstone.models.model_b import finbert_sequence_prophet as fsp

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE"]


def _inputs(tmp_path, n_days=140, seed=0):
    """합성 입력 3개(모델 A CSV, 뉴스 피처, Reddit 피처)를 파일로 쓰고 경로를 돌려준다."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", periods=n_days)
    g = pd.DataFrame([(d, t) for d in days for t in TICKERS], columns=["day", "ticker"])
    n = len(g)
    a = g.rename(columns={"day": "date"}).assign(pred_ret=rng.normal(0, 0.02, n), real_ret=rng.normal(0, 0.05, n))
    a["residual"] = a["real_ret"] - a["pred_ret"]
    news = g.assign(has_sent=rng.random(n) > 0.2, n_articles_z=rng.normal(size=n), n_primary_z=rng.normal(size=n),
                    sent_z=rng.normal(size=n), sent_z_primary=rng.normal(size=n))
    news.loc[~news.has_sent, ["sent_z", "sent_z_primary"]] = np.nan
    red = g.assign(n_scored=rng.integers(0, 50, n), mention_rate_z=rng.normal(size=n) * 3, sent_mean_z=rng.normal(size=n),
                   mention_x_sent_z=rng.normal(size=n))
    red.loc[red.n_scored == 0, "sent_mean_z"] = np.nan
    paths = tmp_path / "a.csv", tmp_path / "news.parquet", tmp_path / "reddit.parquet"
    a.to_csv(paths[0], index=False); news.to_parquet(paths[1], index=False); red.to_parquet(paths[2], index=False)
    return paths


@pytest.fixture
def panel(tmp_path):
    return fsp.prepare_panel(*_inputs(tmp_path))


def test_prepare_panel_matches_build_features(panel):
    feat, sets = panel
    assert sets["news"] == fsp.NEWS_FEATS + ["sent_z_na", "sent_z_primary_na"]
    assert sets["reddit"] == fsp.REDDIT_FEATS + ["log_n_scored", "sent_mean_z_na"]
    assert len(feat) == 140 * len(TICKERS)
    # 노트북과 같은 (ticker, day) 순서
    assert feat[["ticker", "day"]].equals(feat.sort_values(["ticker", "day"])[["ticker", "day"]].reset_index(drop=True))
    cols = sets["news"] + sets["reddit"]
    assert feat[cols].notna().all().all() and (feat[fsp.NEWS_FEATS + fsp.REDDIT_FEATS].abs() <= fsp.CLIP).all().all()


def test_fold_inputs_uses_train_rows_only(panel):
    feat, sets = panel
    feats = sets["news"] + sets["reddit"]
    run = fsp.SequenceProphetRun(feat, sets, fsp.Config(smoke=True), log=lambda *a: None)
    tr_days = run.folds[0][0]
    X1, ymu1, ysd1 = run.fold_inputs(tr_days, feats)
    train = np.isin(run.di, tr_days)
    assert np.allclose(X1[train].mean(0), 0, atol=1e-5)
    # 학습 구간 밖의 피처·ε를 크게 바꿔도 표준화 결과(학습 행)와 ε 통계가 같아야 한다
    feat2 = feat.copy()
    feat2.loc[~train, feats] = feat2.loc[~train, feats] * 100 + 50
    feat2.loc[~train, "residual"] = 9.0
    run2 = fsp.SequenceProphetRun(feat2, sets, fsp.Config(smoke=True), log=lambda *a: None)
    X2, ymu2, ysd2 = run2.fold_inputs(tr_days, feats)
    assert np.allclose(X1[train], X2[train]) and ymu1 == ymu2 and ysd1 == ysd2


def test_windows_stay_within_ticker_and_go_forward(panel):
    run = fsp.SequenceProphetRun(*panel, fsp.Config(), log=lambda *a: None)
    rows, W = run.windows(20)
    assert (W[:, -1] == rows).all()
    assert (run.tick[W] == run.tick[rows][:, None]).all()
    assert (np.diff(run.di[W], axis=1) == 1).all()          # 같은 종목의 연속 거래일
    assert len(rows) == len(TICKERS) * (140 - 19)


def test_inner_split_and_folds_keep_purge(panel):
    run = fsp.SequenceProphetRun(*panel, fsp.Config(), log=lambda *a: None)
    for tr_days, te_days in run.folds:
        assert tr_days.max() + run.cfg.purge < te_days.min()
        fit, val = run.inner_split(tr_days)
        assert fit.max() + run.cfg.purge < val.min() and val.max() == tr_days.max()


def test_select_stage_picks_best_and_keeps_current_on_tie():
    cur = {"hp": {"L": 20}, "score": 0.01}
    res = [{"hp": {"L": 5}, "score": 0.03}, {"hp": {"L": 60}, "score": np.nan}]
    best, rec = fsp.select_stage(cur, res, {"L": [5, 60]})
    assert best["hp"] == {"L": 5} and rec["changed"]
    best, rec = fsp.select_stage(cur, [{"hp": {"L": 5}, "score": 0.01}], {"L": [5]})
    assert best is cur and not rec["changed"]


def test_config_rejects_unknown_model():
    with pytest.raises(ValueError):
        fsp.Config(models=["lstm", "transformer"])


def test_smoke_run_end_to_end(panel):
    feat, sets = panel
    cfg = fsp.Config(sources=[["reddit"], ["news", "reddit"]], smoke=True)
    run = fsp.SequenceProphetRun(feat, sets, cfg, log=lambda *a: None)
    preds = run.run()
    des_input, final = run.prediction_files(preds)

    assert list(des_input.columns) == ["inputs", "day", "ticker", "fold", "model", "seed", "eps_hat", "r_hat", "lo80", "hi80"]
    assert list(final.columns) == ["inputs", "day", "ticker", "fold", "model", "pred_ret", "eps_hat", "r_hat"]
    assert "real_ret" not in des_input and "residual" not in final
    n_test = len(run.test_rows)
    keys = final.groupby(["inputs", "model"]).size()
    assert (keys == n_test).all()
    assert set(keys.index) == {("-", "A_only"), ("-", "ticker_mean")} | {(i, m) for i in run.combos for m in fsp.ALL_MODELS}
    assert np.allclose(final.r_hat, final.pred_ret + final.eps_hat)
    m = des_input[des_input.seed == -1].merge(final, on=["inputs", "model", "day", "ticker"], validate="one_to_one")
    assert len(m) == len(final) and np.allclose(m.eps_hat_x, m.eps_hat_y)
    assert (final.loc[final.model == "A_only", "eps_hat"] == 0).all()
    assert des_input.loc[des_input.model.isin(fsp.PROPHETS), "lo80"].notna().all()

    t = run.tables(preds)
    assert len(t["summary"]) == 2 + len(run.combos) * len(fsp.ALL_MODELS)
    assert t["summary"].loc[("-", "A_only"), "d_ic"] == 0
    assert len(t["criteria"]) == len(run.combos) * (len(fsp.SEQ_MODELS) + len(fsp.PROPHETS))
    assert set(t["compare"]["비교"]) == {"기준선 대비", "소스 추가", "종목별 상수 대비"}
    log = run.search_log()
    assert len(log) == len(run.combos) * (len(fsp.SEQ_MODELS) + len(fsp.PROPHETS)) and log["n_configs"].eq(1).all()


def test_models_option_runs_only_those_models(panel):
    feat, sets = panel
    cfg = fsp.Config(sources=[["reddit"]], models=["ridge", "prophet_flat"], smoke=True)
    run = fsp.SequenceProphetRun(feat, sets, cfg, log=lambda *a: None)
    preds = run.run()
    assert set(preds.model) == {"A_only", "ticker_mean", "ridge", "prophet_flat"}
    t = run.tables(preds)
    assert set(t["compare"]["비교"]) == {"기준선 대비", "종목별 상수 대비"}
    assert list(t["criteria"].index) == [("reddit|s", "prophet_flat")]
