from pathlib import Path

BASE_DIR = Path(__file__).parent
CACHE_DIR = BASE_DIR / "cache"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"

for dir in [CACHE_DIR, MODEL_DIR, OUTPUT_DIR]:
    dir.mkdir(exist_ok=True)

CURRENT_YEAR = 2025
DEFAULT_RACE = "Abu Dhabi"

# Grid position influence (research-backed) [web:22]
GRID_POSITION_WEIGHT = 0.65  # 65% grid influence
PACE_WEIGHT = 0.25  # 25% pace from practice
RACE_CRAFT_WEIGHT = 0.10  # 10% overtaking ability

# Monte Carlo simulation parameters [web:62][web:65]
MONTE_CARLO_SIMULATIONS = 10000  # Run 10k race simulations
OVERTAKE_BASE_PROBABILITY = 0.15  # 15% base overtake chance per lap
INCIDENT_PROBABILITY = 0.08  # 8% chance of incident affecting position

# XGBoost for position prediction [web:11]
XGBOOST_PARAMS = {
    'max_depth': 7,
    'learning_rate': 0.03,
    'n_estimators': 300,
    'objective': 'reg:squarederror',
    'subsample': 0.85,
    'colsample_bytree': 0.85,
    'random_state': 42,
    'tree_method': 'hist'
}

# LightGBM for pace prediction
LIGHTGBM_PARAMS = {
    'boosting_type': 'gbdt',
    'objective': 'regression',
    'num_leaves': 50,
    'learning_rate': 0.03,
    'n_estimators': 300,
    'random_state': 42,
    'verbose': -1
}

# Overtaking model parameters [web:59][web:64]
OVERTAKE_FACTORS = {
    'pace_diff_threshold': 0.3,  # 0.3s faster = high overtake chance
    'drs_bonus': 0.25,  # 25% boost with DRS
    'fresh_tyre_bonus': 0.20,  # 20% boost with fresh tyres
    'track_position_penalty': 0.10  # 10% harder to overtake in dirty air
}

# Live race update frequency
LIVE_UPDATE_INTERVAL = 5  # seconds
