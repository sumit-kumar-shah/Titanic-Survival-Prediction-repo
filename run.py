"""
run.py — Start TitanicSurvivor Flask server.
Usage: python run.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'api'))

from api.app import app
from api.database import init_db

if __name__ == '__main__':
    init_db()
    print('\n TitanicSurvivor is running at http://localhost:5000\n')
    app.run(host='0.0.0.0', port=5000, debug=False)
