import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import pandas as pd
import numpy as np
from feature_engineering import split, FEATURE_COLS


def make_clean_df():
    n = 100
    np.random.seed(0)
    return pd.DataFrame({
        'Survived':    np.random.randint(0,2,n),
        'Pclass':      np.random.choice([1,2,3],n),
        'Sex':         np.random.randint(0,2,n),
        'Age':         np.random.uniform(1,80,n),
        'SibSp':       np.random.randint(0,4,n),
        'Parch':       np.random.randint(0,3,n),
        'Fare':        np.random.uniform(3,300,n),
        'Embarked':    np.random.randint(0,3,n),
        'Title':       np.random.randint(0,5,n),
        'FamilySize':  np.random.randint(1,8,n),
        'IsAlone':     np.random.randint(0,2,n),
        'FareBand':    np.random.randint(0,4,n),
    })


def test_split_size():
    df = make_clean_df()
    X_tr, X_te, y_tr, y_te = split(df, test_size=0.2, seed=42)
    assert len(X_tr) == 80
    assert len(X_te) == 20


def test_feature_count():
    df = make_clean_df()
    X_tr, X_te, y_tr, y_te = split(df)
    assert X_tr.shape[1] == len(FEATURE_COLS) == 11


def test_target_not_in_features():
    assert 'Survived' not in FEATURE_COLS
