import pandas as pd
import numpy as np

from re import sub
from joblib import dump, load

from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

TEXT_FEATURES = ["statement", "statement_context"]
SUBJECT_FEATURE = "subjects"
CATEGORICAL_FEATURES = [
    "speaker_name",
    "speaker_job",
    "speaker_state",
    "speaker_affiliation",
]
LABEL_MAP = {
    "true": 1,
    "mostly true": 1,
    "half true": 1,
    "barely true": 0,
    "false": 0,
    "extremely false": 0,
}

param_distributions = {
    # TfidfVectorizer (text features)
    "preprocessor__text__tfidfvectorizer__ngram_range": [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)],
    "preprocessor__text__tfidfvectorizer__min_df": [1, 2, 3, 4, 5],
    "preprocessor__text__tfidfvectorizer__max_df": [0.8, 0.85, 0.9, 0.95, 1.0],
    "preprocessor__text__tfidfvectorizer__sublinear_tf": [True, False],

    # CountVectorizer (subject features)
    "preprocessor__subjects__min_df": [1, 2, 3, 4, 5],
    "preprocessor__subjects__max_df": [0.8, 0.85, 0.9, 0.95, 1.0],
    "preprocessor__subjects__binary": [True, False],

    # OneHotEncoder (categorical features)
    "preprocessor__categorical__min_frequency": [1, 2, 3, 4, 5],

    # LogisticRegression
    "classifier__alpha": 1 / np.arange(0.05, 2.01, 0.05),
    "classifier__l1_ratio": [0.0, 0.5, 1.0],
    "classifier__class_weight": [None, "balanced"],
}

def _combine_text_features(
    X: pd.DataFrame
) -> pd.Series:
    """
    Combine multiple text features into a single feature for vectorization.

    Parameters
    ----------
    X : pandas.DataFrame
        Input DataFrame containing text features.

    Returns
    -------
    pandas.Series
        Combined text feature as a single Series.
    """

    return X.apply(lambda row: ' '.join(row.values), axis=1)

def _build_pipeline(
    random_state: np.int64 | None = None
) -> Pipeline:
    """
    Build a machine learning pipeline that includes preprocessing and classification.

    Parameters
    ----------
    random_state : np.int64, optional
        Random seed for reproducibility.

    Returns
    -------
    sklearn.pipeline.Pipeline
        A scikit-learn Pipeline object that includes preprocessing and a classifier.
    """

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                make_pipeline(
                    FunctionTransformer(_combine_text_features, feature_names_out="one-to-one"),
                    TfidfVectorizer(),
                ),
                TEXT_FEATURES,
            ),
            (
                "subjects",
                CountVectorizer(token_pattern=r"[^$]+"),
                SUBJECT_FEATURE,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", 
                LogisticRegression(
                    max_iter=10000,
                    solver="saga",
                    random_state=random_state, 
                )
            ),
        ]
    )
    return pipeline

def _normalize_dataframe(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Normalize the input DataFrame by cleaning and preprocessing the data.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame to be normalized.

    Returns
    -------
    pandas.DataFrame
        Normalized DataFrame.
    """

    # Clean the dataset by dropping duplicates and rows with missing labels
    df.drop_duplicates(inplace=True, ignore_index=True)
    if 'Label' in df.columns:
        df.dropna(subset=['Label'], inplace=True, ignore_index=True)

    for col in df.columns:
        # Fill missing values with "unknown" and convert to lowercase strings
        df[col] = df[col].fillna("unknown").astype(str).apply(lambda x: x.strip().lower())
        # remove every punctuation and replace with spaces except for underscores
        df[col] = df[col].apply(lambda x: sub(r'[^$\w\s]', ' ', x).replace('_', ''))
        # remove extra spaces
        df[col] = df[col].apply(lambda x: ' '.join(x.split()))
    
    return df

def train(
    data_path: str,
    n_iter: int = 10,
    model_output_path: str = "model.joblib",
    random_state: int | None = None
) -> RandomizedSearchCV:
    """
    Train a machine learning model using the LIAR-DATASET.

    Parameters
    ----------
    data_path : str
        The path to the input dataset.
    n_iter : int, optional
        The number of iterations for the randomized search.
    model_output_path : str, optional
        The path where the trained model will be saved.
    random_state : int, optional
        Random seed for reproducibility.

    Returns
    -------
    sklearn.model_selection.RandomizedSearchCV
        The best model found during the search.
    """

    # Set a random seed for reproducibility
    rng = np.random.default_rng(random_state)
    
    df = pd.read_csv(data_path) # Load the dataset
    df = _normalize_dataframe(df) # Normalize the dataframe

    y = df['Label'].map(LABEL_MAP) # Binarize the labels
    X = df.drop(columns=['Label']) # Feature

     # Stratified K-Fold cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rng.integers(0, 2**32))

    # Grid Search for hyperparameter tuning
    grid_search = RandomizedSearchCV(
        estimator=_build_pipeline(rng.integers(0, 2**32)),
        param_distributions=param_distributions,
        n_iter=n_iter,            
        cv=skf,
        scoring=['accuracy', 'roc_auc'],
        refit='accuracy',
        n_jobs=-1,
        random_state=rng.integers(0, 2**32)
    )

    grid_search.fit(X, y) # Fit the model
    dump(grid_search.best_estimator_, model_output_path) # Save the best model

    print(f"Best model saved to '{model_output_path}'.")
    print(f"Mean Accuracy: {grid_search.cv_results_['mean_test_accuracy'][grid_search.best_index_]:.4f}")
    print(f"Mean ROC-AUC: {grid_search.cv_results_['mean_test_roc_auc'][grid_search.best_index_]:.4f}", '\n')

    return grid_search

def predict(
    statement_data: dict, 
    model_path: str = "model.joblib"
) -> bool:
    """
    Predict the truthfulness of a statement using a trained model.

    Parameters
    ----------
    statement_data : dict
        The input statement data as a dictionary.
    model_path : str, optional
        The path to the trained model.

    Returns
    -------
    bool
        True if the statement is predicted to be true, False otherwise.
    """

    # Load the trained model pipeline from the specified path
    pipeline = load(model_path)

    # Ensure that all required features are present in the sample, filling missing ones with None
    for feature in pipeline.feature_names_in_:
        if feature not in statement_data:
            statement_data[feature] = None

    input_df = pd.DataFrame([statement_data]) # Convert the input JSON/dict to a single-row DataFrame
    input_df = _normalize_dataframe(input_df) # Normalize the dataframe
    prediction = pipeline.predict(input_df)[0] # Make prediction
    
    return bool(prediction == 1)

def modify(
    statement_data: dict,
    model_path: str = "model.joblib"
) -> dict:
    """
    Modify the input statement data to reverse the prediction of the model.

    Parameters
    ----------
    statement_data : dict
        The input statement data as a dictionary.
    model_path : str, optional
        The path to the trained model.

    Returns
    -------
    dict
        Modified statement data.
    """

    # Create a copy of the input data to avoid modifying the original
    modified_statement_data = statement_data.copy()  

    # Predict the truthfulness of the statement
    prediction = predict(modified_statement_data, model_path)
    target_label = not prediction  # Reverse the prediction

    # Load the trained model pipeline from the specified path
    pipeline = load(model_path)

    # Get feature names and coefficients from the trained model
    feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
    coefficients = pipeline.named_steps['classifier'].coef_[0]

    # Create a DataFrame to hold feature names and their corresponding weights, sorted by weight
    coef_df = pd.DataFrame({
        'Feature_Name': feature_names,
        'Weight': coefficients
    }).sort_values(by='Weight', ascending=prediction)

    modified_features = set() # Keep track of modified features

    # Iterate through the features and modify the statement data based on feature weights
    for _, row in coef_df.iterrows():
        composite_feature = row['Feature_Name']
        prefix, remainder = composite_feature.split("__")


        if (prefix == "text") and (remainder not in modified_statement_data.get("statement", "")):
            modified_statement_data["statement"] = modified_statement_data.get("statement", "") + " " + remainder

        elif (prefix == "subjects") and ("subjects" not in modified_features):
            modified_statement_data["subjects"] = remainder
            modified_features.add('subjects')

        elif prefix == "categorical":
            parts = remainder.split("_")
            feature_name = "_".join(parts[:-1])

            if feature_name in modified_features:
                continue 

            modified_statement_data[feature_name] = parts[-1]
            modified_features.add(feature_name)

        # Check if the modified statement data now produces the target label
        if predict(modified_statement_data, model_path) == target_label: break

    return modified_statement_data
