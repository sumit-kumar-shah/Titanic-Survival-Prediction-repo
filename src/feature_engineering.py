"""
feature_engineering.py
Define feature columns and stratified train/test split.
Technologies: scikit-learn 0.19 (2017), numpy
"""
import numpy as np
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    'Pclass', 'Sex', 'Age', 'SibSp', 'Parch',
    'Fare', 'Embarked', 'Title', 'FamilySize', 'IsAlone', 'FareBand'
]
TARGET_COL = 'Survived'


def split(df, test_size=0.20, seed=42):
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    print('[features] Train:{} | Test:{}'.format(len(X_tr), len(X_te)))
    return X_tr, X_te, y_tr, y_te


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(__file__).replace('/feature_engineering.py', ''))
    from data_pipeline import run_pipeline
    df = run_pipeline()
    split(df)
