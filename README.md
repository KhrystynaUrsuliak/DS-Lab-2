# DS Lab 2 — Data Preprocessing, Visualization and Data Exploration

Implementation of the six tasks from [UNI-DS/DS-Lab-2](https://github.com/UNI-DS/DS-Lab-2), with the original module structure and test suite.

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use Python 3.11 or 3.12. On Linux/macOS, activate with `source venv/bin/activate`.

## Tasks

| Task | Main class | Methods |
|---|---|---|
| 1 | DataQualityAnalyzer | Missingness assessment, indicators, mean/median/mode, KNN and iterative imputation |
| 2 | OutlierAnalyzer | Z-score, IQR, Isolation Forest, LOF, removal, capping and transformations |
| 3 | ScalingAnalyzer | Min-max, standard, robust, max-absolute and power transformations |
| 4 | FeatureEngineeringPipeline | Mathematical, interaction, aggregation, encoding, polynomial features and selection |
| 5 | PreprocessingPipeline | Scikit-learn pipeline, custom transformers, cross-validation and model evaluation |
| 6 | DataPreprocessor | Synthetic case study, missing values, outliers, encoding, feature engineering, scaling, selection, balancing and reports |

## Run individual scripts

```powershell
python src/task1_data_cleaning.py
python src/task2_outlier_detection.py
python src/task3_scaling.py
python src/task4_feature_engineering.py
python src/task5_pipeline.py
python src/task6_case_study.py
```

The modules generate their own reproducible synthetic datasets and save visualizations locally. Tasks 5 and 6 can also generate a fitted model and a JSON preprocessing report respectively.

## Interactive dashboard

```powershell
python -m streamlit run app.py
```

Use the sidebar to navigate between all six tasks and view results from the implemented methods.

## Testing

```powershell
python -m pytest tests/ -v
```

The 239 original test functions are retained. GitHub Actions runs them on pushes and pull requests. See the Actions tab for actual results.

## Methodological notes

Missingness correlations are exploratory indicators, not proof of MCAR, MAR or MNAR. Task 5 fits preprocessing steps inside cross-validation folds. Task 6 is an exploratory preprocessing demonstration; when using it for predictive modeling, fit all learned transformations and resampling only on the training data. Target encoding and group statistics in Task 4 also require training-only fitting or out-of-fold encoding for unbiased model evaluation. Generated plots and fitted models should be regenerated rather than copied from example results.
