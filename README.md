# Iris Recognition

Biometrics project: an iris-based user identification system with rejection of people who are not enrolled in the system.

## Scope

The system implements a classic iris recognition pipeline:

1. pupil and outer iris boundary segmentation,
2. iris ring normalization using Daugman's rubber sheet model,
3. binary texture encoding with Gabor filters and local ordinal comparisons,
4. masked Hamming distance matching,
5. final decision: identify an enrolled user or reject an out-of-system sample.

The key algorithmic parts are implemented inside the project. Libraries are used for basic image processing, numerical operations, and visualization.

## Data

The final experiment uses the CASIA-Iris-Interval dataset. Raw data is not included in the repository and is ignored by `.gitignore`.

Download the data with Kaggle CLI:

```powershell
python -m pip install kaggle
New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle"
```

After downloading the Kaggle API token from `Account -> Settings -> API -> Create New Token`, place `kaggle.json` here:

```text
%USERPROFILE%\.kaggle\kaggle.json
```

Then run:

```powershell
New-Item -ItemType Directory -Force "data\raw"
kaggle datasets download -d swoyam2609/casia-iris-interval -p "data\raw" --unzip
```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running The Project

Inspect the dataset structure:

```powershell
python run.py inspect --data-root "data/raw/CASIA-Iris-Interval" --eye all
```

Run the full experiment for 100 enrolled users and 100 out-of-system people:

```powershell
python run.py run-full --data-root "data/raw/CASIA-Iris-Interval" --users 100 --impostors 100 --eye all --enroll-count 3 --validation-count 1 --test-count 1 --output-dir "outputs/interval_100x100_final"
```

Results are saved in:

```text
outputs/interval_100x100_final
```

If `--output-dir` is omitted, the program creates a new timestamped directory.
## Data Split

One biometric class means one specific iris, for example `001_R` or `001_L`.

In the final split, enrolled users and out-of-system people are disjoint also at the physical person level. This means that no person used as an enrolled user appears in the out-of-system set.

Final experiment setup:

- 100 enrolled users,
- 100 other physical people outside the system,
- 3 enrollment images per enrolled user,
- 1 validation image per enrolled user for threshold selection,
- 1 test image per enrolled user for final testing,
- separate validation and test samples for out-of-system people.

## Final Results

Test set result:

- open-set accuracy: 90.5%,
- closed-set accuracy: 89.0%,
- FAR: 0.0%,
- FRR: 19.0%,
- misidentification rate: 0.0%.

Decision threshold selected on the validation set: `0.405`.

Most important output files:

- `summary.json` - main experiment metrics,
- `summary.md` - final metrics table,
- `predictions_test.csv` - system decisions for test samples,
- `thresholds_validation.csv` - threshold analysis,
- `far_frr.png` - FAR/FRR plot,
- `distance_distribution_test.png` - Hamming distance distribution,
- `split.json` - enrolled user and out-of-system person split.

## Documentation

Methodology: `docs/methodology.md`.

Formal report: `docs/report.md`.
