"""
data_pipeline.py
Load and clean the Titanic CSV.
Technologies: pandas (2017), numpy (2017)
"""
import pandas as pd
import numpy as np
from pathlib import Path

RAW  = Path(__file__).parent.parent / 'data' / 'titanic.csv'
PROC = Path(__file__).parent.parent / 'data' / 'titanic_clean.csv'


def load_raw(path=None):
    path = path or RAW
    df = pd.read_csv(str(path))
    print('[pipeline] Loaded {} rows'.format(len(df)))
    return df


def extract_title(df):
    """Pull title out of Name: 'Smith, Mr. John' -> 'Mr'"""
    df = df.copy()
    df['Title'] = df['Name'].str.extract(r',\s*([A-Za-z]+)\.', expand=False)
    rare = ['Dr', 'Rev', 'Col', 'Major', 'Capt', 'Lady', 'Mme', 'Mlle']
    df['Title'] = df['Title'].replace(rare, 'Rare')
    df['Title'] = df['Title'].fillna('Mr')
    return df


def clean(df):
    df = df.copy()

    # --- Title ---
    df = extract_title(df)

    # --- Age: fill NaN with median per Title ---
    for title in df['Title'].unique():
        mask = df['Title'] == title
        median_age = df.loc[mask, 'Age'].median()
        if pd.isna(median_age):
            median_age = df['Age'].median()
        df.loc[mask & df['Age'].isna(), 'Age'] = median_age

    # --- Embarked: fill 2 NaN with mode ---
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # --- Drop high-null and non-informative columns ---
    df = df.drop(columns=['Cabin', 'Ticket', 'Name', 'PassengerId'],
                 errors='ignore')

    # --- Feature engineering ---
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone']    = (df['FamilySize'] == 1).astype(int)
    df['FareBand']   = pd.qcut(df['Fare'], 4, labels=[0, 1, 2, 3]).astype(int)

    # --- Encode categoricals ---
    df['Sex']      = (df['Sex'] == 'female').astype(int)
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2}).fillna(0).astype(int)
    title_map      = {'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Rare': 4}
    df['Title']    = df['Title'].map(title_map).fillna(0).astype(int)

    df = df.dropna(subset=['Survived']).reset_index(drop=True)
    print('[pipeline] After cleaning: {} rows'.format(len(df)))
    return df


def validate(df):
    required = ['Survived', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch',
                'Fare', 'Embarked', 'Title', 'FamilySize', 'IsAlone', 'FareBand']
    missing = [c for c in required if c not in df.columns]
    assert not missing, 'Missing columns: {}'.format(missing)
    assert df['Survived'].isna().sum() == 0
    assert set(df['Survived'].unique()).issubset({0, 1})
    print('[pipeline] Validation passed')


def save(df):
    df.to_csv(str(PROC), index=False)
    print('[pipeline] Saved -> {}'.format(PROC))
    return PROC


def run_pipeline():
    df = load_raw()
    df = clean(df)
    validate(df)
    save(df)
    return df


if __name__ == '__main__':
    run_pipeline()
