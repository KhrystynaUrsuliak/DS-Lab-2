"""Interactive dashboard for all six data preprocessing tasks."""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.task1_data_cleaning import DataQualityAnalyzer, create_sample_dataset_with_missing
from src.task2_outlier_detection import OutlierAnalyzer, create_sample_dataset_with_outliers
from src.task3_scaling import ScalingAnalyzer, create_sample_dataset
from src.task4_feature_engineering import FeatureEngineeringPipeline, create_sample_dataset as engineering_dataset
from src.task5_pipeline import PreprocessingPipeline, create_sample_dataset_with_issues
from src.task6_case_study import DataPreprocessor, create_complex_synthetic_dataset

st.set_page_config(page_title="Lab 2 — Data Preprocessing", layout="wide")
st.title("Lab 2 — Data Preprocessing & Visualization")
task = st.sidebar.radio("Select task", [
    "1. Missing values", "2. Outliers", "3. Scaling", "4. Feature engineering",
    "5. Integrated pipeline", "6. Case study"
])

def show_fig(fig):
    if fig is not None:
        st.pyplot(fig)
        plt.close(fig)

def download(df, name):
    st.download_button("Download CSV", df.to_csv(index=False), file_name=name, mime="text/csv")

if task.startswith("1."):
    analyzer = DataQualityAnalyzer(create_sample_dataset_with_missing())
    quality = analyzer.assess_data_quality()
    st.metric("Missing values", sum(quality["missing_values"].values()))
    st.dataframe(pd.DataFrame({"Missing":quality["missing_values"], "Percentage":quality["missing_percentage"]}))
    strategy = st.selectbox("Imputation", ["mean","median","most_frequent","knn","iterative"])
    result = analyzer.knn_imputation() if strategy == "knn" else analyzer.iterative_imputation() if strategy == "iterative" else analyzer.simple_imputation(strategy)
    col = st.selectbox("Feature", analyzer.data.select_dtypes(include=np.number).columns)
    st.write(analyzer.identify_missing_pattern(col), "(heuristic, not a definitive diagnosis)")
    st.metric("Remaining missing values", int(result.isna().sum().sum()))
    show_fig(analyzer.visualize_missing_data())
    show_fig(analyzer.visualize_imputation_comparison(col))
    st.dataframe(analyzer.compare_imputation_methods())
    download(result, "imputed_data.csv")

elif task.startswith("2."):
    analyzer = OutlierAnalyzer(create_sample_dataset_with_outliers())
    method = st.selectbox("Detection", ["iqr","zscore","isolation_forest","lof"])
    mask = {"iqr":analyzer.detect_outliers_iqr,"zscore":analyzer.detect_outliers_zscore,
            "isolation_forest":analyzer.detect_outliers_isolation_forest,"lof":analyzer.detect_outliers_lof}[method]()
    st.metric("Flagged rows", int(mask.any(axis=1).sum()))
    treatment = st.selectbox("Treatment", ["Remove flagged rows","IQR capping","Log transform","Power transform"])
    if treatment == "Remove flagged rows":
        result = analyzer.remove_outliers(method)
    elif treatment == "IQR capping":
        result = analyzer.cap_outliers()
    elif treatment == "Log transform":
        result = analyzer.transform_outliers_log()
    else:
        result = analyzer.transform_outliers_boxcox()
    st.dataframe(analyzer.get_outlier_summary())
    show_fig(analyzer.visualize_outliers_boxplot())
    show_fig(analyzer.visualize_outliers_scatter("feature1","feature2"))
    show_fig(analyzer.visualize_treatment_comparison("feature1"))
    download(result, "treated_data.csv")

elif task.startswith("3."):
    df, target = create_sample_dataset()
    analyzer = ScalingAnalyzer(df,target)
    method = st.selectbox("Scaling", ["minmax","standard","robust","maxabs","power"])
    result = {"minmax":analyzer.apply_minmax_scaling,"standard":analyzer.apply_standard_scaling,
              "robust":analyzer.apply_robust_scaling,"maxabs":analyzer.apply_maxabs_scaling,
              "power":analyzer.apply_power_transform}[method]()
    st.dataframe(analyzer.get_scaling_summary())
    show_fig(analyzer.visualize_distributions())
    show_fig(analyzer.visualize_boxplots())
    if st.button("Compare model performance"):
        st.dataframe(analyzer.compare_model_performance())
    download(result,"scaled_data.csv")

elif task.startswith("4."):
    df,y = engineering_dataset(n_samples=200,n_features=5,n_categorical=2)
    p = FeatureEngineeringPipeline()
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    categorical = df.select_dtypes(exclude=np.number).columns.tolist()
    operations = st.multiselect("Mathematical operations", ["log","sqrt","square","cube"], default=["log","square"])
    result = p.create_mathematical_features(df,numeric[:3],operations)
    if st.checkbox("Pairwise interactions",value=True):
        result = p.create_interaction_features(result,[(numeric[0],numeric[1])])
    if st.checkbox("Polynomial features"):
        result = p.create_polynomial_features(result,numeric[:2])
    encoding = st.selectbox("Categorical encoding", ["one-hot","label","frequency"])
    if encoding == "one-hot":
        result = p.encode_onehot(result,categorical)
    elif encoding == "label":
        result = p.encode_label(result,categorical)
    else:
        result = p.encode_frequency(result,categorical)
    st.metric("Engineered columns",len(p.engineered_features))
    st.dataframe(p.get_feature_catalog())
    X = result.select_dtypes(include=np.number).fillna(0)
    if st.button("Calculate feature importance"):
        selected,scores = p.select_features_model_based(X,y,n_features=10)
        st.bar_chart(pd.Series(scores,index=X.columns).sort_values(ascending=False).head(10))
    download(result,"engineered_data.csv")

elif task.startswith("5."):
    X,y = create_sample_dataset_with_issues(n_samples=300,n_features=10)
    imputer = st.selectbox("Imputation",["mean","median","knn"])
    outliers = st.selectbox("Outlier detection",["iqr","zscore"])
    scaler = st.selectbox("Scaling",["standard","robust","minmax"])
    engineer = st.checkbox("Feature engineering",value=True)
    select = st.checkbox("Feature selection",value=True)
    if st.button("Train and evaluate",type="primary"):
        p = PreprocessingPipeline()
        p.create_pipeline(imputer_strategy=imputer,outlier_method=outliers,scaler_type=scaler,
                          feature_engineering=engineer,feature_selection=select,n_features=10)
        X_train,X_test,y_train,y_test = p.prepare_data(X,y)
        p.fit_pipeline(X_train,y_train)
        metrics = p.evaluate_pipeline(X_test,y_test)
        st.metric("Test accuracy",f"{metrics['accuracy']:.3f}")
        st.metric("ROC AUC",f"{metrics['roc_auc']:.3f}")
        show_fig(p.visualize_confusion_matrix(y_test,p.pipeline.predict(X_test)))
        cv = p.cross_validate(X,y)
        show_fig(p.visualize_cv_scores(cv["scores"]))

else:
    n = st.slider("Samples",100,1000,300,100)
    missing = st.slider("Missing rate",0.0,0.3,0.15,0.05)
    strategy = st.selectbox("Missing value strategy",["simple","knn","iterative"])
    balanced = st.checkbox("Balance classes",value=False)
    df = create_complex_synthetic_dataset(n_samples=n,n_features=10,missing_rate=missing)
    p = DataPreprocessor(df,"target")
    quality = p.assess_data_quality()
    st.metric("Original rows",quality["total_samples"])
    st.metric("Missing cells",quality["missing_values"]["total"])
    st.dataframe(pd.Series(quality["missing_values"]["by_column"],name="Missing"))
    if st.button("Run preprocessing",type="primary"):
        result = p.preprocess_pipeline({"missing_strategy":strategy,"balance_classes":balanced})
        st.write(p.preprocessing_steps)
        st.metric("Final features",result.shape[1])
        st.metric("Remaining missing cells",int(result.isna().sum().sum()))
        st.dataframe(result.head(20))
        show_fig(p.visualize_correlations())
        download(result,"preprocessed_data.csv")
