"""
train.py
Train Logistic Regression, Random Forest, KNN.
Compare with cross-validation, save best model.
Technologies: scikit-learn 0.19 (2017), matplotlib 2.2, seaborn 0.9
"""
import sys
import os
import warnings
from pathlib import Path
import numpy as np
import joblib

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics         import (roc_auc_score, roc_curve,
                                     accuracy_score, classification_report,
                                     confusion_matrix)

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).parent))

from data_pipeline       import run_pipeline
from feature_engineering import split, FEATURE_COLS

MODELS_DIR = Path(__file__).parent.parent / 'models'
STATIC_DIR = Path(__file__).parent.parent / 'api' / 'static'
MODELS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)


def make_pipe(clf):
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf',    clf),
    ])


def get_models():
    return {
        'LogisticRegression': (
            make_pipe(LogisticRegression(
                class_weight='balanced', max_iter=1000, random_state=42
            )),
            {'clf__C': [0.01, 0.1, 1.0, 10.0]}
        ),
        'RandomForest': (
            make_pipe(RandomForestClassifier(
                class_weight='balanced', random_state=42, n_jobs=-1
            )),
            {'clf__n_estimators': [100, 200],
             'clf__max_depth':    [None, 5, 10],
             'clf__min_samples_split': [2, 5]}
        ),
        'KNN': (
            make_pipe(KNeighborsClassifier()),
            {'clf__n_neighbors': [3, 5, 7, 11],
             'clf__weights':     ['uniform', 'distance']}
        ),
    }


def tune(name, pipe, params, X_tr, y_tr):
    print('  Tuning {}...'.format(name))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(pipe, params, cv=cv, scoring='roc_auc', n_jobs=-1)
    gs.fit(X_tr, y_tr)
    print('  {} CV AUC={:.4f}'.format(name, gs.best_score_))
    return gs.best_estimator_


def evaluate(name, model, X_te, y_te):
    y_prob = model.predict_proba(X_te)[:, 1]
    y_pred = model.predict(X_te)
    auc    = roc_auc_score(y_te, y_prob)
    acc    = accuracy_score(y_te, y_pred)
    print('  [Test] {} AUC={:.4f}  Acc={:.4f}'.format(name, auc, acc))
    print(classification_report(y_te, y_pred,
          target_names=['Perished', 'Survived']))
    return {'auc': auc, 'acc': acc, 'y_prob': y_prob, 'y_pred': y_pred}


def plot_roc(results, y_te):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors  = {'LogisticRegression': '#1a5276',
                'RandomForest':      '#27ae60',
                'KNN':               '#c0392b'}
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_te, res['y_prob'])
        ax.plot(fpr, tpr, lw=2, color=colors.get(name, 'gray'),
                label='{} (AUC={:.3f})'.format(name, res['auc']))
    ax.plot([0,1],[0,1],'k--', lw=1, label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves — TitanicSurvivor')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(str(STATIC_DIR / 'roc_curve.png'), dpi=120)
    plt.close('all')
    print('[train] ROC curve saved')


def plot_cm(best_name, y_te, y_pred):
    cm  = confusion_matrix(y_te, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Perished', 'Survived'],
                yticklabels=['Perished', 'Survived'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix — {}'.format(best_name))
    plt.tight_layout()
    plt.savefig(str(STATIC_DIR / 'confusion_matrix.png'), dpi=120)
    plt.close('all')
    print('[train] Confusion matrix saved')


def plot_feature_importance(rf_model):
    try:
        imp = rf_model.named_steps['clf'].feature_importances_
        idx = np.argsort(imp)[::-1]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(range(len(imp)), imp[idx], color='#2874a6')
        ax.set_xticks(range(len(imp)))
        ax.set_xticklabels([FEATURE_COLS[i] for i in idx],
                           rotation=45, ha='right', fontsize=9)
        ax.set_title('Feature Importance (Random Forest)')
        ax.set_ylabel('Importance')
        plt.tight_layout()
        plt.savefig(str(STATIC_DIR / 'feature_importance.png'), dpi=120)
        plt.close('all')
        print('[train] Feature importance saved')
    except Exception as e:
        print('[train] Could not save feature importance: {}'.format(e))


def plot_survival_stats(df_clean):
    """Survival rate by Sex and Pclass bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # by Sex (0=male, 1=female)
    sex_rate = df_clean.groupby('Sex')['Survived'].mean()
    axes[0].bar(['Male','Female'], [sex_rate.get(0,0), sex_rate.get(1,0)],
                color=['#2874a6','#c0392b'])
    axes[0].set_title('Survival Rate by Sex')
    axes[0].set_ylabel('Survival Rate')
    axes[0].set_ylim(0, 1)

    # by Pclass
    pc_rate = df_clean.groupby('Pclass')['Survived'].mean()
    axes[1].bar(['1st','2nd','3rd'],
                [pc_rate.get(1,0), pc_rate.get(2,0), pc_rate.get(3,0)],
                color=['#27ae60','#f39c12','#c0392b'])
    axes[1].set_title('Survival Rate by Passenger Class')
    axes[1].set_ylabel('Survival Rate')
    axes[1].set_ylim(0, 1)

    plt.suptitle('TitanicSurvivor — Survival Statistics', fontsize=12)
    plt.tight_layout()
    plt.savefig(str(STATIC_DIR / 'survival_stats.png'), dpi=120)
    plt.close('all')
    print('[train] Survival stats chart saved')


def train():
    print('\n=== TitanicSurvivor — Training Pipeline ===\n')

    df_clean = run_pipeline()
    X_tr, X_te, y_tr, y_te = split(df_clean)

    models = get_models()
    trained = {}
    for name, (pipe, params) in models.items():
        trained[name] = tune(name, pipe, params, X_tr, y_tr)

    print('\n--- Test evaluation ---')
    results = {}
    for name, model in trained.items():
        results[name] = evaluate(name, model, X_te, y_te)

    best_name  = max(results, key=lambda n: results[n]['auc'])
    best_model = trained[best_name]
    best_res   = results[best_name]
    print('\nBest model: {}  AUC={:.4f}'.format(best_name, best_res['auc']))

    joblib.dump(best_model, str(MODELS_DIR / 'best_pipeline.pkl'))
    meta = {
        'model_name': best_name,
        'test_auc':   round(best_res['auc'], 4),
        'test_acc':   round(best_res['acc'], 4),
        'feature_cols': FEATURE_COLS,
        'all_aucs':   {n: round(r['auc'], 4) for n, r in results.items()},
    }
    joblib.dump(meta, str(MODELS_DIR / 'model_meta.pkl'))
    print('[train] Model saved')

    plot_roc(results, y_te)
    plot_cm(best_name, y_te, best_res['y_pred'])
    plot_survival_stats(df_clean)
    if best_name == 'RandomForest':
        plot_feature_importance(best_model)

    print('\nTraining complete!')
    return best_model, meta


if __name__ == '__main__':
    train()
