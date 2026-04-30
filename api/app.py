"""
api/app.py — Flask application (2017 stack).
Technologies: Flask 1.0, vanilla Python json
"""
import sys
import json
from pathlib import Path

from flask import Flask, request, jsonify, render_template, send_from_directory

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent))

import predict as predictor
from database import init_db, insert, get_history

STATIC_DIR    = str(Path(__file__).parent / 'static')
TEMPLATES_DIR = str(Path(__file__).parent / 'templates')
MODELS_DIR    = Path(__file__).parent.parent / 'models'

app = Flask(
    __name__,
    static_folder=STATIC_DIR,
    template_folder=TEMPLATES_DIR,
)


@app.before_first_request
def startup():
    init_db()
    print('[app] DB initialised')


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def dashboard():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict_route():
    try:
        body = request.get_json(force=True)

        pclass      = int(body['pclass'])
        sex_raw     = str(body['sex']).lower()
        sex         = 1 if sex_raw == 'female' else 0
        age         = float(body['age'])
        sibsp       = int(body['sibsp'])
        parch       = int(body['parch'])
        fare        = float(body['fare'])
        emb_raw     = str(body.get('embarked', 'S')).upper()
        embarked    = {'S': 0, 'C': 1, 'Q': 2}.get(emb_raw, 0)
        title_raw   = str(body.get('title', 'Mr'))
        rare_titles = ['Dr','Rev','Col','Major','Capt','Lady','Mme','Mlle']
        if title_raw in rare_titles:
            title_raw = 'Rare'
        title       = {'Mr':0,'Miss':1,'Mrs':2,'Master':3,'Rare':4}.get(title_raw, 0)
        family_size = sibsp + parch + 1
        is_alone    = 1 if family_size == 1 else 0
        fare_band   = 0 if fare < 7.91 else (1 if fare < 14.454 else (2 if fare < 31 else 3))

        result = predictor.predict(
            pclass=pclass, sex=sex, age=age, sibsp=sibsp, parch=parch,
            fare=fare, embarked=embarked, title=title,
            family_size=family_size, is_alone=is_alone, fare_band=fare_band
        )

        insert({
            'pclass': pclass, 'sex': sex, 'age': age,
            'sibsp': sibsp, 'parch': parch, 'fare': fare,
            'embarked': embarked, 'title': title,
            'family_size': family_size, 'is_alone': is_alone,
            'fare_band': fare_band,
            **result
        })

        return jsonify(result)

    except FileNotFoundError:
        return jsonify({'error': 'Model not trained. Run: python src/train.py'}), 503
    except (KeyError, ValueError) as e:
        return jsonify({'error': 'Bad input: {}'.format(str(e))}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/history')
def history_route():
    limit = int(request.args.get('limit', 10))
    return jsonify({'predictions': get_history(limit)})


@app.route('/metrics')
def metrics_route():
    import joblib
    mp = MODELS_DIR / 'model_meta.pkl'
    if not mp.exists():
        return jsonify({'error': 'Model not trained yet'}), 503
    meta = joblib.load(str(mp))
    return jsonify({k: v for k, v in meta.items() if k != 'feature_cols'})


@app.route('/health')
def health_route():
    model_ready = (MODELS_DIR / 'best_pipeline.pkl').exists()
    return jsonify({'status': 'ok', 'model_ready': model_ready})


if __name__ == '__main__':
    init_db()
    app.run(host='0.0.0.0', port=5000, debug=False)
