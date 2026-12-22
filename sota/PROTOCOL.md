# Locked before the June run (2026-12-22)

| Item | Value |
|---|---|
| Frozen model | the published P6 ranker (scores in `scores_test.parquet`), not refitted |
| Adapter | conditional logit, 8 terms: frozen score, history, 5 surprises, tree head |
| Duration model and head | fitted on data before 2024-05-09, not refitted |
| Calibration of theta | 16–31 May, on the P5 ranker's out-of-sample scores |
| Online update | delayed Newton step, forgetting 0.98 per decision time (chosen on the holdout, 9–15 May) |
| **H1 (primary)** | Hit@1 of the online method − published ranker, 95 % paired day bootstrap above 0 |
| H2 | online − static theta above 0 |
| H3 | the gain needs trips under way: method − the same method without them, above 0 |

June was already scored once for the seven Stage 6 models. No choice here used June, but it is a second look at the month,
so a fresh month (July 2024 or later) would be the cleaner confirmation.

# Locked before the July run (2026-12-22, written before the file was downloaded)

July 2024 has never been opened in this project. It is scored once, whatever the result.

| Item | Value |
|---|---|
| Method | exactly the June one: head trained up to 8 May, theta calibrated on 16–31 May, forgetting 0.98 |
| Frozen baselines | B3, B4 and the ranker with the Stage 6 settings, fitted on 1 April – 31 May; the refit must reproduce the saved June scores first |
| Not refitted on June | every model is one month older than in the June test |
| Calendar | 4 July counts as a holiday, like Memorial Day and Juneteenth |
| **H1 (primary)** | online method − frozen ranker, 95 % paired day bootstrap of Hit@1 above 0 |
| H2, H3 | as in June: online − static; method − the same method without trips under way |
