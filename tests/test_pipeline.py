import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import pandas as pd
import numpy as np
import pytest
from data_pipeline import clean, validate, extract_title


def make_df():
    return pd.DataFrame({
        'PassengerId': [1,2,3,4],
        'Survived':    [0,1,1,0],
        'Pclass':      [3,1,2,3],
        'Name':        ['Smith, Mr. John','Jones, Mrs. Mary','Brown, Miss. Sue','White, Dr. Bob'],
        'Sex':         ['male','female','female','male'],
        'Age':         [22.0, np.nan, 35.0, 45.0],
        'SibSp':       [1,0,0,0],
        'Parch':       [0,0,0,0],
        'Ticket':      ['A1','B2','C3','D4'],
        'Fare':        [7.5, 71.3, 15.0, 8.0],
        'Cabin':       [np.nan, 'C85', np.nan, np.nan],
        'Embarked':    ['S','C',np.nan,'S'],
    })


def test_title_extraction():
    df = make_df()
    df = extract_title(df)
    assert 'Title' in df.columns
    assert df.loc[0,'Title'] == 'Mr'
    assert df.loc[1,'Title'] == 'Mrs'
    assert df.loc[2,'Title'] == 'Miss'
    assert df.loc[3,'Title'] == 'Rare'   # Dr -> Rare


def test_age_imputed():
    df = make_df()
    cleaned = clean(df)
    assert cleaned['Age'].isna().sum() == 0


def test_embarked_imputed():
    df = make_df()
    cleaned = clean(df)
    assert cleaned['Embarked'].isna().sum() == 0


def test_family_size_created():
    df = make_df()
    cleaned = clean(df)
    assert 'FamilySize' in cleaned.columns
    # row 0: sibsp=1 parch=0 -> FamilySize=2
    assert cleaned.loc[0,'FamilySize'] == 2


def test_is_alone():
    df = make_df()
    cleaned = clean(df)
    # row 1: sibsp=0 parch=0 -> IsAlone=1
    assert cleaned.loc[1,'IsAlone'] == 1


def test_sex_encoded():
    df = make_df()
    cleaned = clean(df)
    assert set(cleaned['Sex'].unique()).issubset({0,1})


def test_validate_passes():
    df = make_df()
    cleaned = clean(df)
    validate(cleaned)   # must not raise


def test_validate_fails_missing_col():
    df = make_df()
    cleaned = clean(df)
    bad = cleaned.drop(columns=['FamilySize'])
    with pytest.raises(AssertionError):
        validate(bad)
