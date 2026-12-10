# Known-truth benchmark for evaluating AI antibiotic policies from ICU health records

Code for the manuscript *Can retrospective evaluation certify AI antibiotic policies for sepsis? A known-truth
benchmark on real intensive care trajectories* by Nan Wang, Kuankuan Sun (School of Economics and Management, Dalian University of Technology) and Bo Zhang
(School of Management, Zhengzhou University), currently under review. Citation details will be added on publication.

The code:

1. builds a culture-anchored ICU decision cohort from MIMIC-IV v3.1 (9,126 decision points);
2. keeps the real covariate trajectories and adds a synthetic infection layer, giving six semi-synthetic scenarios
   in which the true value of any history-dependent antibiotic policy is obtained by simulation;
3. learns ten policies for antibiotic timing and regimen class (T4-style individualized regime, fitted Q iteration
   with linear and recurrent representations, CQL- and BCQ-style offline reinforcement learning, class
   recommendations at the clinician's start, a 6-h deadline and a forced start);
4. scores fourteen evaluation methods (concordance analyses, IS, WIS, PDWIS, and FQE, DR and WDR with three
   nuisance models) against the truth, and applies the same policies and methods to MIMIC-IV.

## Data

MIMIC-IV is available to credentialed users through PhysioNet (https://physionet.org/content/mimiciv/) under its
data use agreement. **No data are included here.** Derived files are individual-level data covered by the same
agreement: keep them on your own machine and do not share them. All scripts print only aggregate statistics, and
counts below 10 are suppressed.

## Requirements

- Python 3.14 and the packages in `requirements.txt` (the versions we used; PyTorch runs on CPU).
- The MIT-LCP `mimic-code` repository (https://github.com/MIT-LCP/mimic-code), commit `e3e0310`, for the
  official MIMIC-IV schema and derived concepts.
- About 10 GB of free local disk for the DuckDB database and derived files.

Paths are set with environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `MIMIC_RAW_DIR` | MIMIC-IV v3.1 folder with `hosp/` and `icu/` (`*.csv.gz` as downloaded) | `/mnt/host/mimic-iv-3.1` |
| `MIMIC_CODE_DIR` | `mimic-code/mimic-iv` | `~/code/mimic-code/mimic-iv` |
| `MIMIC_WORK_DIR` | local working folder: database, cohort, benchmark outputs | `~/mimic` |
| `PAPER_DIR` | output folder for figures and supplementary tables | set it, e.g. `$PWD/outputs` |

## Run order

```bash
export MIMIC_RAW_DIR=/path/to/mimic-iv-3.1 MIMIC_CODE_DIR=/path/to/mimic-code/mimic-iv \
       MIMIC_WORK_DIR=$HOME/mimic PAPER_DIR=$PWD/outputs
cd timing

# 1. Database and cohort
python ../mimic/build_db.py                  # DuckDB views over the raw files; derived concept tables
python build_cohort.py                       # cohort.parquet, panel.parquet (3-h steps, 24 h before to 48 h after t0)

# 2. Semi-synthetic scenarios (real trajectories, synthetic infection layer)
python semisynth_timing.py --scenarios conf_mid          # shared real context (context.npz)
python semisynth_multiclass.py --scenarios mc_mid,mc_high
python semisynth_het.py --scenarios het_high,lin_high
python semisynth_lowtime.py                              # realistic-timing scenarios mc_lowtime, het_lowtime

# 3. Benchmark: learn policies, evaluate, compare with the truth
python run_evalbench.py                                  # 4 original scenarios x 10 draws, n = 9,126 and 3,000
python run_evalbench.py --scenarios mc_lowtime,het_lowtime --sizes 9126
python evalbench_pooled.py                               # pooled summaries
python run_robust.py                                     # FQE intervals with refit bootstrap
python run_supp.py                                       # supplementary analyses S1-S3

# 4. MIMIC-IV application (five random splits)
python evalbench_real.py
python run_robust_real.py
python run_supp_real.py

# 5. Figures and tables
python make_table1.py                                    # Table 1 (printed as Markdown)
python make_fig1_eswa.py                                 # Fig. 1 (schematic; uses make_fig1.py)
python make_figures.py                                   # Figs 2-6 and the plotted summaries (CSV)
python make_supp_tables.py                               # Supplementary Tables 5-8 (labelled 1-4 in the output)
python make_supp_table_cohort.py                         # Supplementary Table 1 (cohort characteristics, aggregate; labelled 5)
python make_supp_tables2.py                              # Supplementary Tables 2-4 (labelled 6-8)
python make_graphical_abstract.py                        # graphical abstract
```

The runners in steps 3 and 4 write one file per task (scenario × draw × sample size, or split) and skip finished
tasks when restarted, so an interrupted run resumes where it stopped; `--workers` sets the number of parallel
processes and `--summary-only` summarizes what is on disk. On a CPU-only workstation each runner takes several hours
to about a day.

Thread counts change floating-point results slightly. The benchmark runners set `OMP_NUM_THREADS=2`,
`OPENBLAS_NUM_THREADS=1` and `TORCH_THREADS=2` unless these are already set. Our MIMIC-IV results were produced with
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=8`; with other settings, estimates that use large importance weights can
differ in the third decimal.

## Names in the paper and in the code

The code, command-line options and result files use short identifiers; the paper uses readable names
(`timing/labels.py` holds the mapping).

| Paper | Code | | Paper | Code |
|---|---|---|---|---|
| Comorbidity-mid | `mc_mid` | | T4-ICE | `t4_ice` |
| Comorbidity-high | `mc_high` | | FQI-linear | `fqi_lin` |
| Nonlinear-high | `het_high` | | FQI-deep | `fqi_deep` |
| Linear-high | `lin_high` | | FQI-CQL | `fqi_cql` |
| Comorbidity-realistic | `mc_lowtime` | | FQI-BCQ | `fqi_bcq` |
| Nonlinear-realistic | `het_lowtime` | | Class-Q | `natpol_q` |
| | | | Class-BCQ | `natpol_bcq` |
| | | | Class-single | `best_single` |
| | | | Deadline-6h | `deadline_6h_A` |
| | | | Forced-start | `forced_s0_A` |

## Layout

- `mimic/`: database build and shared helpers (`safe.py`: paths, connection, small-cell suppression, sanitized
  error messages).
- `timing/`: cohort, scenario generators (`semisynth_*.py`), policy execution and truth (`sim_policy.py`), policy
  learning and evaluation (`evalbench.py`, `natpol.py`, `multiclass.py`, `estimators.py`), MIMIC-IV application
  (`evalbench_real.py`, `analyze_multiclass_real.py`), robustness and supplementary analyses (`evalbench_robust*.py`,
  `evalbench_supp.py`), runners (`run_*.py`) and figure and table scripts (`make_*.py`).

Section numbers in docstrings refer to the authors' pre-specified analysis plan.

## License

[MIT](LICENSE)
