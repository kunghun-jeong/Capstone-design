# AI Sector Stock Forecaster

**Does investor text improve a time-series foundation model?**  
A leakage-controlled study of news and Reddit signals for ranking ten AI-sector stocks.

Team 6 · Capstone Design Project (SWE3028) · Sungkyunkwan University · Fall 2026  
Advisor: Prof. Tamer Abuhmed

| Deliverable | Where |
|---|---|
| Final technical report (IEEE two-column) | [`docs/Team6_Technical_Report.pdf`](docs/Team6_Technical_Report.pdf) · LaTeX source in [`paper/`](paper/) |
| Final presentation slides | [`docs/Team6_Final_Presentation.pdf`](docs/Team6_Final_Presentation.pdf) |
| Interactive demo (single HTML file, works offline) | [`demo/index.html`](demo/index.html) — download and open in a browser |
| Experiment reports and result tables | [`reports/`](reports/) (see [Experiment index](#experiment-index)) |

---

## Summary

We forecast the **3-trading-day return** of ten AI-sector stocks
(NVDA, AMD, MU, TSM, AVGO, MRVL, MSFT, GOOGL, AMZN, META) and ask one question:
*can sentiment from financial news and Reddit explain what a strong price-based model misses?*

- **Model A** — [Chronos-2](https://arxiv.org/abs/2510.15821), a zero-shot time-series foundation model, given
  price history plus six macro covariates.
- **Model B** — a text model that predicts Model A's error `ε = r − Â` from news and Reddit features.
- **Final forecast** — `Â + B̂`. Text helps only if this ranks the ten stocks better than Model A alone.

**Result: a bounded negative result.** Across more than **230 Model B configurations** (FinBERT, fine-tuned SocBERT,
sentence embeddings; Ridge, XGBoost, MLP, RNN/LSTM/GRU, Prophet; a hybrid BiLSTM, HGS-tuned TabNet and dynamic
ensemble selection adapted from our advisor's prior work), **none met the pre-registered criterion** of improving
Model A's information coefficient (IC = 0.0387 over 866 test days) with a 95% interval above zero.

| Finding | Number |
|---|---|
| Model A alone, daily cross-sectional IC (866 test days, 2023-04-19 – 2026-09-30) | **0.0387** (t = 1.90) |
| Superior-predictive-ability test over 226 stored configurations | **p = 0.976** |
| Reddit sentiment IC with the *past* 3-day return vs the *next* 3-day return | **+0.087 vs −0.003** |
| Smallest ΔIC detectable with this sample (standard error ≈ 0.010) | **≈ 0.02** |

Why it did not work: Reddit sentiment **follows** prices rather than leading them, and the volatility information
that Reddit mention volume carries is already in price-based controls. With 866 test days, effects smaller than
ΔIC ≈ 0.02 cannot be detected, so we report a bounded negative result rather than proof that text has no effect.

## How it works

```mermaid
flowchart LR
    P["Prices + 6 macro series<br/>(yfinance, U.S. Treasury)"] --> A["Model A<br/>Chronos-2, zero-shot<br/>3-day return Â"]
    N["News<br/>(Alpaca/Benzinga, Massive)"] --> F["Ticker-day text features<br/>mention-volume & sentiment<br/>deviation vs past 60 days"]
    R["Reddit, 7 subreddits<br/>(Arctic Shift archive)"] --> F
    F --> B["Model B<br/>predicts ε = r − Â"]
    A --> S["Final forecast<br/>Â + B̂"]
    B --> S
    S --> E["Evaluation<br/>daily Spearman IC across 10 stocks<br/>ΔIC = IC(A+B) − IC(A)"]
```

**Point-in-time alignment.** Every post and article is converted to U.S. Eastern time and assigned to an NYSE trading
day; anything published after the close (early closes included), on weekends or on holidays moves to the next
trading day. Features for day *t* use only information available at the close of *t*
([`trading_calendar.py`](src/capstone/data/news_preprocessing/trading_calendar.py)).

**Text features** (per source, ticker and day): robust z-score of `log(1 + mentions)` against the previous 60 trading
days, the same deviation for mean sentiment, their product, and a no-text indicator — 6 news + 5 Reddit = 11 features.
Sentiment is `P(positive) − P(negative)` from FinBERT, and in later rounds from a SocBERT model fine-tuned on our own
hand-labeled Reddit posts (Reddit polarity accuracy 0.548 → 0.683).

## Data

| Source | Unit | Size (2021-01-04 – 2026-09-30) |
|---|---|---|
| Price + macro (Model A) | stock-day | 14,420 |
| News (Alpaca/Benzinga, Massive), title + summary | article–ticker | 177,267 |
| Reddit (r/stocks, r/investing, r/StockMarket, r/Semiconductors, r/NVDA_Stock, r/AMD_Stock, r/wallstreetbets) | post–ticker | 1,424,983 |

**Data files are not in this repository.** `data/` is git-ignored; raw news and Reddit text are not redistributed
for licensing and privacy reasons. Only code, derived aggregate results (`reports/`) and figures are published.

## Evaluation protocol

- **Metric:** daily cross-sectional Spearman IC between predicted and realized 3-day returns of the ten stocks,
  averaged over days; the quantity of interest is ΔIC = IC(A + B) − IC(A) on the same days.
- **Walk-forward splits:** five expanding-window blocks, 866 test days (2023-04-19 – 2026-09-30); training ends three
  trading days before each test block (**purge**), because 3-day returns overlap.
- **Dev / holdout:** model and hyperparameter choices use the first four blocks only; the last block
  (2026-01-22 – 2026-09-30) is looked at once per round.
- **Uncertainty:** 95% intervals of ΔIC from a circular block bootstrap (5-day blocks, 2,000 resamples).
- **Pre-registration:** from round 2 on, each experiment's design, primary metric and decision rule were committed
  to this repository *before* running it.
- **Multiple testing:** Hansen's SPA test over all stored configurations; Benjamini–Hochberg FDR for subgroup tests.
- **Baseline rule:** no baseline may take Model A's output as an input, because `ε = r − Â` is mechanically
  correlated with `Â` and would inflate the score.

## Results

All numbers are on the walk-forward test days and relative to Model A on the same days.

| Model B | Final IC | ΔIC vs Model A [95% CI] | Report |
|---|---|---|---|
| v1 · FinBERT sentiment, best of 9 (Reddit, XGBoost) | 0.0398 | +0.0011 (single seed, no CI) | [`model_b_experiment_2021.md`](reports/model_b_experiment_2021.md) |
| v2 · Sentence embeddings + Ridge (news + Reddit), best of 16 | 0.0486 | +0.0099 [−0.0064, +0.0263] | [`model_b_embedding_experiment.md`](reports/model_b_embedding_experiment.md) |
| Fine-tuned SocBERT sentiment, XGBoost (round D1) | 0.0472 | +0.0085 [−0.0075, +0.0244] | [`model_b_final_report.md`](reports/model_b_final_report.md) |
| Hybrid BiLSTM + DFBL random-forest head, k = 10 | — | +0.0147 [−0.0055, +0.0348] | [`model_b_temporal_experiment.md`](reports/model_b_temporal_experiment.md) |
| RNN / LSTM / GRU / Prophet, best of 15 (news, Prophet linear) | 0.0395 | +0.0008 [−0.0237, +0.0252] | [`model_b_finbert_sequence_prophet_experiment_2021.md`](reports/model_b_finbert_sequence_prophet_experiment_2021.md) |
| TabNet tuned by hunger games search (direction target) | −0.0048 | below Model A | [`model_b_final_report.md`](reports/model_b_final_report.md) |
| v3 · Dynamic ensemble selection, 11 features † | 0.0331 | −0.0028 [−0.0167, +0.0113] | [`model_b_dynamic_ensemble_experiment_2021.md`](reports/model_b_dynamic_ensemble_experiment_2021.md) |
| Conditional analysis (16 methods × 28 conditions) | — | 0 of 448 tests significant at FDR q < 0.1 | [`model_b_conditional_analysis.md`](reports/model_b_conditional_analysis.md) |

† DES needs a reference period, so it is evaluated on 693 test days, where Model A's IC is 0.0359.
The only interval that excluded zero — a tabular control with ticker identity (ΔIC +0.0155 [+0.0003, +0.0301]) —
did not replicate across sources or time periods. v1, v2 and v3 are the three versions shown in the demo.

## Repository layout

```
Capstone-design/
├── src/capstone/                  # library code (tested)
│   ├── data/                      #   collectors: Alpaca, Massive, FNSPID, IR press releases, Reddit (Arctic Shift)
│   │   ├── news_preprocessing/    #   normalize, trading-day alignment, dedup, noise flags, FinBERT, ticker-day features
│   │   └── reddit_preprocessing/  #   the same steps for Reddit
│   ├── features/sentiment/        #   FinBERT / SocBERT scoring and ticker-day aggregation
│   ├── models/model_a/            #   chronos2.py — Model A forecasts (modelA_full.csv)
│   ├── models/model_b/            #   walk-forward experiment, BiLSTM, sequence/Prophet, DES
│   └── eval/                      #   conditional (subgroup) analysis
├── scripts/                       # command-line entry points: fetch_*, preprocess_*, score_*, run_model_a_*, run_model_b_*
├── notebooks/                     # Colab notebooks for Model A and the main Model B experiments
├── configs/                       # tickers, subreddits, preprocessing and sentiment settings (YAML)
├── reports/                       # one report per experiment + result CSVs and figures
├── tests/                         # pytest suite mirroring src/, incl. synthetic-data leakage checks
├── paper/                         # LaTeX source of the technical report (IEEE format)
├── docs/                          # final report and slides (PDF), preprocessing design notes (docs/plans/)
├── demo/                          # interactive demo (self-contained HTML)
├── data/                          # raw / interim / processed — git-ignored, not distributed
├── requirements.txt               # core dependencies (CI)
└── requirements-sentiment.txt     # pinned extras for sentiment scoring
```

`AGENTS.md`, `CLAUDE.md` and `HARNESS.md` are working rules for contributors and AI coding agents
(setup, branch strategy, danger zones). The experiment reports in `reports/` and the design notes in `docs/plans/`
are written in Korean; the technical report summarizes all of them in English.

## Getting started

Python 3.11 is used in CI. No API key or data file is needed to run the tests.

```bash
git clone https://github.com/kunghun-jeong/Capstone-design.git
cd Capstone-design
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest            # unit tests, incl. walk-forward leakage checks on synthetic data
```

To view the demo, open `demo/index.html` in any browser (no server or internet connection needed).

### Running the pipeline

Collecting news needs API keys in a `.env` file at the repository root (see `.env.example`):
`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` (Alpaca) and `MASSIVE_API_KEY` (Massive). Reddit (Arctic Shift),
yfinance and U.S. Treasury data need no key. FinBERT/SocBERT scoring and Chronos-2 inference were run on
Google Colab (free-tier T4 GPU). Most scripts print their options with `--help`.

```bash
# 1. Collect
TICKERS=NVDA,AMD,MU,TSM,AVGO,MRVL,MSFT,GOOGL,AMZN,META
python scripts/fetch_alpaca_news.py  --symbols $TICKERS --start 2020-10-01 --end 2026-11-30
python scripts/fetch_massive_news.py --symbols $TICKERS --start 2020-10-01 --end 2026-11-30
python scripts/fetch_reddit.py --help

# 2. Preprocess + sentiment -> data/processed/{news,reddit}/ (ticker-day parquet)
python scripts/preprocess_news.py
python scripts/score_news_sentiment.py
python scripts/preprocess_reddit.py
python scripts/score_reddit_sentiment.py

# 3. Model A (Chronos-2) -> data/processed/model_a/modelA_full.csv
python scripts/run_model_a_chronos2.py

# 4. Model B experiments (see the experiment index below)
python scripts/train_model_b.py --help
```

## Experiment index

| Step | Code | Notebook | Report |
|---|---|---|---|
| News collection | `scripts/fetch_alpaca_news.py`, `fetch_massive_news.py` (pilots: `fetch_fnspid_news.py`, `fetch_ir_press_releases.py`) | | `reports/alpaca_news_report.md`, `massive_news_report.md`, `fnspid_news_report.md`, `ir_press_releases_report.md` |
| Reddit collection | `scripts/fetch_reddit.py` | | `reports/reddit_arctic_shift_report.md` |
| Preprocessing + FinBERT | `scripts/preprocess_{news,reddit}.py`, `score_{news,reddit}_sentiment.py` | | `docs/plans/*.md`, `reports/reddit_preprocessing_report.md`, `reddit_sentiment_report.md` |
| Model A: Chronos-2 vs TimesFM-3.0 | `scripts/run_model_a_chronos2.py` | `modelA_predict.ipynb`, `modelA_chronos2_vs_timesfm3.ipynb` | `reports/model_a_chronos2_vs_timesfm3.md` |
| Model B v1: FinBERT + Ridge / XGBoost / MLP | `scripts/train_model_b.py` | | `reports/model_b_experiment_2021.md` |
| Model B v2: sentence embeddings | | `modelB_embedding.ipynb` | `reports/model_b_embedding_experiment.md` |
| Exploration rounds 1–6 (SocBERT heads and fine-tuning, TabNet + HGS, SPA test, frozen final candidate) | `scripts/run_model_b_v2.py`, `socbert_heads.py`, `finetune_socbert.py`, `run_model_b_round{1..6}*.py`, `run_model_b_final_round.py`, `run_model_b_final_candidate.py` | | `reports/model_b_final_report.md` |
| Hybrid BiLSTM (DFBL / MRBL) and controls | `scripts/run_model_b_temporal.py`, `run_model_b_bilstm.py`, `run_model_b_robust.py` | | `reports/model_b_temporal_experiment.md` |
| RNN / LSTM / GRU / Prophet | `scripts/run_model_b_finbert_sequence_prophet.py` | `modelB_finbert_sequence_prophet.ipynb` | `reports/model_b_finbert_sequence_prophet_experiment_2021.md` |
| Model B v3: dynamic ensemble selection | `scripts/run_model_b_finbert_des.py` | `modelB_dynamic_ensemble.ipynb` | `reports/model_b_dynamic_ensemble_experiment_2021.md` |
| Conditional (subgroup) analysis | `src/capstone/eval/conditional.py`, `scripts/validate_conditional_analysis.py` | `conditional_analysis.ipynb` | `reports/model_b_conditional_analysis.md` |

## Team

| Member | Role |
|---|---|
| Kunghun Jeong | News preprocessing (noise filter, FinBERT scoring) and the Model B framework; sentence-embedding and hybrid BiLSTM experiments; technical report |
| Junggil Kim | Alpaca news and Reddit pipelines; follow-up exploration rounds (SocBERT fine-tuning, TabNet + HGS) and the final statistical tests; presentation slides |
| Dahye Guk | Model A notebook; LLM labeling pilot; conditional (subgroup) tests; presentation slides |
| Minkyoung Seo | Massive news, market data and Model A forecasts; sequence/Prophet models and dynamic ensemble selection; demo |

Development used feature branches and pull requests reviewed before merging to `main`, with a pytest suite run
by GitHub Actions on every pull request.

## Acknowledgments

We thank our advisor, Prof. Tamer Abuhmed, for suggesting the architectures we adapted (hybrid BiLSTM,
metaheuristic-tuned TabNet, dynamic ensemble selection) and for feedback throughout the project,
and TA Jaebin Lee for course logistics.
