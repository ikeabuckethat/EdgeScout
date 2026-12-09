# EdgeScout Phase 1B — historical NFL research implementation

## Actual status
- Official nflverse schedule CSV was readable through web retrieval, but curl, direct file download, and the Python downloader could not transfer the full file into the execution environment (DNS failure). No full dataset was downloaded. The 23-game excerpt is manually transcribed factual fields from lines 1–23 of the official schedule CSV; it is incomplete by design. The source had 7,549 text lines including its header at review, not a locally verified row count.
- `python pipeline.py --smoke` ran on the 23 actual games (15 week 1 train, 8 week 2 test). `python verify.py` passed 6 tests. This is an engineering check, not evidence of predictive skill. The reduced logistic model is not ES-NFL-001. No historical EPA values were available. Unit fixtures contain constructed values only to exercise code paths, never as empirical data or performance results.
- The full model and independent scoring script are implemented, but no genuine full-season fit or full backtest has been executed. No prediction market or sportsbook data is used, no live forecasts or trading functionality is present.

## Minimal one-time execution on an internet-enabled computer
From the extracted folder, with Python 3.13 installed:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline.py --download
python independent_metrics.py results/holdout_predictions.csv --out results/independent_holdout.json
```

The downloader caches each official source file, writes atomically, and stops if downloads, schema or coverage checks fail. Re-run `python pipeline.py` to use cached inputs. Upload the results folder (and optionally data folder) to EdgeScout for review. If the download works in a browser but not Python, use the official URLs below and save the raw files in `data/`. Do not substitute unofficial mirrors without verifying permissions and provenance. Do not bypass network restrictions. If a schema check fails, retain its error and do not silently relax it.

## Sources and attribution
- nflverse / Lee Sharpe, NFL schedules: https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv ; https://github.com/nflverse/nfldata ; https://github.com/nflverse/nflverse-data/releases/tag/schedules
- nflverse / nflfastR team game summaries: https://github.com/nflverse/nflverse-data/releases/tag/stats_team ; download pattern `https://github.com/nflverse/nflverse-data/releases/download/stats_team/stats_team_week_{year}.csv.gz` for 2010–2025.
- Data documentation: https://nflreadr.nflverse.com/reference/load_team_stats.html ; https://nflreadr.nflverse.com/articles/dictionary_schedules.html ; https://nflreadr.nflverse.com/articles/dictionary_team_stats.html
- Licensing statement: https://github.com/nflverse and https://github.com/nflverse/nflreadpy ; datasets generally CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), with special terms for other datasets such as FTN. This implementation uses schedule and team stats only, not FTN data. Verify any source-specific license changes before reuse. Schedule excerpt modified by selecting 12 columns and 23 rows; attribution retained here.

## Frozen design (v0.1)
Regular-season 2010–2025: 2010–2012 warmup, 2013–2019 training, 2020–2022 diagnostic validation, 2023–2025 holdout. Season counts 256 before 2021, 272 from 2021 except 271 completed games in 2022. Canceled BUF–CIN handled explicitly. Model target is unconditional home win; ties count as non-wins for scoring, as half outcomes for Elo updates. This is not a contract settlement model. Initial Elo 1500; K=20; 55-point home advantage only for Home, not Neutral; 67% rating carryover between seasons; no margin-of-victory update. These constants are unoptimized design choices. Franchise relocation aliases are explicit. All predictions for a calendar date are computed before using any result from that date. Previous regular-season games carry across the offseason; playoff outcomes are excluded. Rest uses reported schedule fields; no current-game scores, EPA, odds, injuries, weather or closing lines enter features. EPA is an approximate recorded offensive EPA per recorded attempt (passing EPA + rushing EPA divided by pass attempts + carries + sacks suffered), weighted over prior eight regular-season games. Defensive EPA is opponents' corresponding offensive EPA; a positive defensive advantage means the home team allowed less. No history uses a neutral zero prior, with counts stored for audit; warmup limits cold-start effects. Regression: StandardScaler and L2 logistic regression C=1, training only, no tuning on validation/holdout. Test features may update from previously completed test games, not from same-day outcomes. Current nflverse EPA and schedule data can have retrospective revisions, so historical timestamp authenticity and EPA model training-vintage leakage are not established. Date batching is conservative but not a substitute for real historical publication timestamps. No claimed edge.

## Outputs
- `results/smoke_results.json`, `smoke_predictions.csv`, `smoke_calibration.csv`, `smoke_features.csv`: actual excerpt results.
- `results/unit_tests.log`, `download_attempt.log`: execution evidence.
- Full-run outputs (not present yet): source manifest with SHA-256 hashes, raw and cohort audits, features, validation/holdout predictions and calibration, historical results JSON, fitted joblib model, independent holdout report. Raw sources retained in data/.
- `independent_metrics.py`: separate scoring formulas and paired four-week block bootstrap for full holdout (not executed on full historical data). Blocks are approximate; no external independent review. Six unit tests include future/same-day outcome invariance, row ordering, duplicate and missing-score rejection, EPA lag and fitting on a mathematical fixture, separate score recomputation. No fixture-derived numerical results saved as sports performance.

## Free automation (not deployed)
A manual-trigger GitHub Actions workflow is included. On a public repository, standard GitHub-hosted runner usage is free under current published rules. Keep billing disabled/avoid paid runners and review storage policy; artifact retention is seven days. Create a repository with these files and run the workflow once. Optional commented weekly schedule can be enabled for recurring historical re-audits; it is NOT a prospective forecast system, and repeated holdout evaluation must not be used for tuning. Public repository exposes its contents, so never upload secrets/personal information. Scheduled public workflows may be disabled after 60 days without repository activity; GitHub may delay scheduled runs. Artifacts are temporary and should be downloaded for reproducibility. A local scheduled job on an existing Mac is an alternative (must be powered on and online). No deployment or account creation has occurred. Future prospective recording requires separately designed immutable forecast ledger, event time/availability verification and model freezing; market access/permissions remain separate blockers.

GitHub docs: https://docs.github.com/en/actions/concepts/billing-and-usage ; https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows
