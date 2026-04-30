# TitanicSurvivor — Passenger Survival Predictor

Predicts whether a Titanic passenger survived using Logistic Regression, Random Forest, and KNN — served via Flask with a dark-themed browser dashboard.

Tech stack:— Flask, scikit-learn, pandas, numpy, matplotlib, vanilla JS

## Quick Start

### 1. Python 3.6+ required
```bash
python --version
```

### 2. Create and activate virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model
```bash
python src/train.py
```

### 5. Start the server
```bash
python run.py
```
Open **http://localhost:5000**

### 6. Run tests
```bash
pytest tests/ -v
```

## API Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET  | `/`        | Dashboard UI |
| POST | `/predict` | Predict survival |
| GET  | `/history` | Past predictions |
| GET  | `/metrics` | Model metrics |
| GET  | `/health`  | Health check |

## Example curl
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"pclass":1,"sex":"female","age":28,"sibsp":0,"parch":0,
       "fare":100,"embarked":"C","title":"Mrs"}'
```
