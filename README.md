# Ask Before You Sense

Code and results for **"Ask Before You Sense: A Cross-Participant Benchmark of Self-Report and
Physiological Signals for Predicting Cybersickness in Virtual Reality"**, by Jawaria Mubarik Ali and
Syed Tanweer Shah Bukhari (University of Central Punjab, Lahore, Pakistan). Manuscript in
preparation.

**The question.** A VR system meets a new user. What tells it more about how sick this person will
become: their EEG, heart and breathing signals, or one earlier answer to a symptom question?

**The answer.** The earlier answer. All errors below are for people who were not used for training.

![The estimators and their accuracy](figures/fig2_estimators.png)

| COVRD, 53 people, 204 driving phases | Mean absolute error (0–160 scale) | Picks the sicker of two people |
|---|---|---|
| Median of the same driving phase | 14.45 | 50% (chance) |
| Six physiological features | 17.17 | 42% |
| Physiology, used only when expected to help | 14.33 | 57% |
| **One earlier self-report** | **8.84** | **80%** |
| Self-report and physiology | 8.81 | 80% |

- The self-report was more accurate than the phase median in all 200 random regroupings of the people.
- A questionnaire midway through the session identified 13 of the 15 people who finished in the
  sickest quarter, with 10 false alarms among the other 45.
- The choice of information explained 98% of the variation in error across 20 models, and the choice
  of learning algorithm 0.5%.

## Quick start

Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m pytest          # recomputes the main published values, takes a few seconds
python run_all.py         # every analysis whose data are present, about 3 minutes on two cores
```

The COVRD files needed for the main results are included. VRWalking and CoReTurn have to be
downloaded from their authors; [data/README.md](data/README.md) explains how. Scripts whose data are
missing are skipped, and their published results stay in `results/`.

To run one analysis, for example the main benchmark:

```bash
python -m analysis.covrd_benchmark
```

## Where each result comes from

| Paper | Script | Result files |
|---|---|---|
| Tables 3 and 4, Figs. 2, 3(b) and 6 | `analysis/covrd_benchmark.py` | `results/covrd/` |
| Fig. 3(a) | `analysis/covrd_redraws.py` | `results/covrd/data/redraws_200.csv` |
| Tables 5–8 and 11, Figs. 4, 5(a) and 8 | `analysis/covrd_timing.py` | `results/covrd/` |
| Table 10, Fig. 7 | `analysis/covrd_information_by_algorithm.py` | `results/covrd/` |
| One symptom item, personal traits, 104 features | `analysis/covrd_items_traits_features.py` | `results/covrd/data/` |
| Fig. 5(b, c), minute-7 question | `analysis/vrwalking.py` | `results/vrwalking/` |
| Answers from an earlier day | `analysis/coreturn_prepare.py`, `analysis/coreturn.py` | `results/coreturn/` |
| Table 9 | `analysis/table_09.py` | `results/Table_09_physiology_in_three_datasets.csv` |

[results/README.md](results/README.md) explains the files and their columns. To redraw the figures
(needs pdfLaTeX and Poppler), run `python -m figures.source.make_figures`.

## Contents

```
cybersickness/   estimators, error measures and data loading
analysis/        one script per part of the paper
data/            COVRD inputs, and where to get the other datasets
results/         published results as CSV files
figures/         figures as PDF and PNG, with the code that draws them
tests/           checks against the published values
```

`cybersickness/estimators.py` is the place to start reading. The self-report estimator is one
median-regression line per driving phase, from the previous score to the next.

## What is not included

- The training code of the 13 neural networks. Their results are in `results/archived/`.
- The step that averages the COVRD feature windows into six values per phase. Its output is
  `data/covrd/six_physiological_features.csv`.
- Raw recordings. They belong to the dataset authors.

## Citation

Please cite the paper; [CITATION.cff](CITATION.cff) has the details. If you use the data, also cite
the dataset authors listed in [data/README.md](data/README.md).

## Licence

The code is under the [MIT licence](LICENSE). The files in `data/covrd/` come from the COVRD dataset
(CC BY 4.0) and keep that licence.
