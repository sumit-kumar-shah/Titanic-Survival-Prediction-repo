"""
predict.py
Load best pipeline and run inference.
Technologies: scikit-learn 0.19, joblib (2017)
"""
import sys
import numpy as np
import joblib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from feature_engineering import FEATURE_COLS

MODELS_DIR = Path(__file__).parent.parent / 'models'


def load_model():
    model = joblib.load(str(MODELS_DIR / 'best_pipeline.pkl'))
    meta  = joblib.load(str(MODELS_DIR / 'model_meta.pkl'))
    return model, meta


def map_title(title_str):
    rare = ['Dr', 'Rev', 'Col', 'Major', 'Capt', 'Lady', 'Mme', 'Mlle']
    t = title_str.strip()
    if t in rare:
        t = 'Rare'
    return {'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Rare': 4}.get(t, 0)


def map_embarked(e):
    return {'S': 0, 'C': 1, 'Q': 2}.get(str(e).strip().upper(), 0)


def risk_label(prob):
    if prob >= 0.70:
        return 'High'
    elif prob >= 0.40:
        return 'Medium'
    return 'Low'


def predict(pclass, sex, age, sibsp, parch, fare,
            embarked, title, family_size, is_alone, fare_band):
    model, meta = load_model()

    row = np.array([[
        pclass, sex, age, sibsp, parch,
        fare, embarked, title, family_size, is_alone, fare_band
    ]], dtype=float)

    prob  = float(model.predict_proba(row)[0][1])
    label = int(model.predict(row)[0])

    return {
        'survival':     'Survived' if label == 1 else 'Did not survive',
        'probability':  round(prob, 4),
        'survival_pct': '{}%'.format(round(prob * 100, 1)),
        'chance_level': risk_label(prob),
        'model_name':   meta['model_name'],
        'model_auc':    meta['test_auc'],
    }


if __name__ == '__main__':
    # Test: female, 1st class = high survival
    r = predict(pclass=1, sex=1, age=28, sibsp=0, parch=0,
                fare=100, embarked=0, title=2,
                family_size=1, is_alone=1, fare_band=3)
    print('Female 1st class:', r)

    # Test: male, 3rd class = low survival
    r = predict(pclass=3, sex=0, age=25, sibsp=0, parch=0,
                fare=7, embarked=0, title=0,
                family_size=1, is_alone=1, fare_band=0)
    print('Male 3rd class:', r)
