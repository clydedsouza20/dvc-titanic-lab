# DVC Lab — Titanic Survival Prediction Pipeline

**Course:** MLOps @ Northeastern University  
**Lab:** DVC (Data Version Control)  
**Based on:** [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps/tree/main/Labs)

---

## My Modifications

| Area | Original Lab | My Version |
|------|-------------|------------|
| **Dataset** | Original lab dataset | Titanic (891 passengers, survival prediction) |
| **Task** | Basic classification | Binary classification: Survived (1) vs Did Not Survive (0) |
| **Feature Engineering** | Minimal | FamilySize, IsAlone engineered features + missing value imputation |
| **Models** | Single model | Random Forest + Logistic Regression (switchable via `params.yaml`) |
| **Metrics** | Accuracy only | Accuracy, F1, Precision, Recall, ROC-AUC |
| **Outputs** | metrics.json | metrics.json + Confusion Matrix + ROC Curve plots |

---

## Project Structure

```
dvc-lab/
├── data/
│   ├── raw/titanic.csv             # Raw dataset (tracked by DVC)
│   └── processed/                  # train.csv, test.csv (tracked by DVC)
├── models/model.pkl                # Trained model (tracked by DVC)
├── results/                        # metrics.json + plots (tracked by DVC)
├── src/
│   ├── data_load.py                # Stage 1: Load Titanic data
│   ├── preprocess.py               # Stage 2: Feature engineering + split
│   ├── train.py                    # Stage 3: Train model
│   └── evaluate.py                 # Stage 4: Metrics + plots
├── dvc.yaml                        # DVC pipeline definition
├── params.yaml                     # All configurable parameters
└── requirements.txt
```

---

## Setup & Running

### 1. Clone and install

```bash
git clone <your-repo-url>
cd dvc-lab
pip install -r requirements.txt
```

### 2. Initialize Git and DVC

```bash
git init
dvc init
git add .
git commit -m "Initialize DVC Titanic lab"
```

### 3. Set up a local DVC remote

```bash
mkdir -p /tmp/dvc-remote
dvc remote add -d local_remote /tmp/dvc-remote
git add .dvc/config
git commit -m "Add DVC local remote"
```

### 4. Run the full pipeline

```bash
dvc repro
```

Runs all 4 stages: `data_load → preprocess → train → evaluate`

### 5. Push data and view metrics

```bash
dvc push
dvc metrics show
```

Expected output:
```
Path                   accuracy    f1_score    precision    recall    roc_auc
results/metrics.json   0.8212      0.7634      0.8101       0.7225    0.8754
```

---

## Experiment: Switch Models

```bash
# In params.yaml, change model_type to "logistic_regression", then:
dvc repro

# Compare metrics between runs
dvc metrics diff
```

---

## Dataset

**Titanic Passenger Survival**
- 891 passengers, 8 features
- Target: Survived (1 = yes, 0 = no)
- Features: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
- Engineered: FamilySize, IsAlone

---

## Key DVC Commands

| Command | Purpose |
|---------|---------|
| `dvc init` | Initialize DVC in a Git repo |
| `dvc repro` | Run pipeline, skip unchanged stages |
| `dvc push` | Upload data/models to remote |
| `dvc pull` | Download data/models from remote |
| `dvc metrics show` | Display tracked metrics |
| `dvc metrics diff` | Compare metrics between commits |
| `dvc dag` | Visualize the pipeline graph |
| `dvc params diff` | See what params changed |
