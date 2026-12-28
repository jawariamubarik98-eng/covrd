# Results

Published values as CSV files. Errors and gains are in points of the scale named in the file. A
positive gain means a lower error than the reference. `ci_low` and `ci_high` are the limits of the 95%
interval from resampling participants.

| Folder | Content |
|---|---|
| `covrd/tables/` | the COVRD tables of the paper, and `Values_quoted_in_the_text.csv` |
| `covrd/data/` | predictions for all 204 phases, the 200 redraws and the numbers behind the plots |
| `vrwalking/` | one spoken rating a minute, 32 people |
| `coreturn/` | answers carried over between sessions on different days |
| `archived/` | results whose code is not in this repository (see below) |
| `Table_09_physiology_in_three_datasets.csv` | physiology added to the context and to the answer |

## Which participants

| Outcomes | People | Used for |
|---|---|---|
| 204 phases with usable physiology | 53 | Tables 3, 4 and 9, the Phase 3 rows of Table 8, Figs. 2, 3 and 6 |
| 155 of them, without Phase 1 | 52 | Table 10, Fig. 7 |
| all questionnaire scores, one person left out at a time | 60 | Tables 5–7, the Phase 2 rows of Table 8, Table 11, Figs. 4, 5(a) and 8 |
| 206 phases, before two were excluded | 53 | the neural networks, which have their own reference |

## Names used in the files

| Name | Meaning |
|---|---|
| phase median | median score of the training participants in the same phase |
| physiological | phase median corrected by the six physiological features |
| reliability-aware, gated | the same correction, used only when it is predicted to help |
| previous score, unchanged | the person's own score from the phase before |
| self-report | a line fitted to the person's score from the phase before |
| `fold` | which of the five held-out groups the person belonged to (0–4) |
| `within_phase_concordance` | probability that the sicker of two people is identified; 0.50 is chance |
| `gate_use_pct` | percentage of phases in which the correction was used |
| `sickest_quarter` | 1 for the 15 people with the highest scores after Phase 4 |

## Archived results

| File | Content |
|---|---|
| `archived/neural_networks.csv` | 13 neural networks trained on the ordered feature windows, same five folds |
| `archived/questionnaire_before_exposure.csv` | the questionnaire filled in before driving, carried forward to the later phases |

In `covrd/data/`, the files `single_symptom_items.csv`, `personal_traits.csv` and
`physiology_104_features.csv` can be recomputed only with the optional files described in
[data/README.md](../data/README.md).
