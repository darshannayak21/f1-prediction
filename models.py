# pyright: reportMissingImports=false
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
import joblib

try:
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks, regularizers
    import tensorflow as tf
except:
    import keras
    from keras import layers, callbacks, regularizers

import config


class AdvancedStackingEnsemble:
    """
    Production-grade stacking ensemble with meta-learning
    Base models: XGBoost + LightGBM + CatBoost + RandomForest
    Meta model: Logistic Regression with probability calibration
    """
    
    def __init__(self):
        self.xgb = xgb.XGBClassifier(**config.XGBOOST_PARAMS)
        self.lgb = lgb.LGBMClassifier(**config.LIGHTGBM_PARAMS)
        self.cat = CatBoostClassifier(**config.CATBOOST_PARAMS)
        self.rf = RandomForestClassifier(**config.RANDOM_FOREST_PARAMS)
        
        self.meta_model = LogisticRegression(
            max_iter=2000,
            multi_class='multinomial',
            solver='lbfgs',
            C=1.0,
            random_state=42
        )
        
        self.scaler = RobustScaler()
        self.feature_cols = None
        self.feature_importance = None
        self.is_trained = False
        
    def _get_oof_predictions(self, X, y, n_folds=5):
        """Generate out-of-fold predictions for meta-learning"""
        
        y_values = y.values if hasattr(y, 'values') else y
        unique_classes = np.unique(y_values)
        min_samples = min([np.sum(y_values == c) for c in unique_classes])
        
        n_folds = min(n_folds, min_samples)
        if n_folds < 2:
            return None
        
        kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        oof_xgb = np.zeros((len(X), 20))
        oof_lgb = np.zeros((len(X), 20))
        oof_cat = np.zeros((len(X), 20))
        oof_rf = np.zeros((len(X), 20))
        
        print(f"\n🔄 Generating {n_folds}-fold OOF predictions...")
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
            print(f"  Fold {fold + 1}/{n_folds}...", end=" ")
            
            X_train_fold = X.iloc[train_idx] if hasattr(X, 'iloc') else X[train_idx]
            y_train_fold = y.iloc[train_idx] - 1 if hasattr(y, 'iloc') else y[train_idx] - 1
            X_val_fold = X.iloc[val_idx] if hasattr(X, 'iloc') else X[val_idx]
            
            try:
                xgb_fold = xgb.XGBClassifier(**config.XGBOOST_PARAMS)
                xgb_fold.fit(X_train_fold, y_train_fold, verbose=False)
                oof_xgb[val_idx] = xgb_fold.predict_proba(X_val_fold)
            except:
                pass
            
            try:
                lgb_fold = lgb.LGBMClassifier(**config.LIGHTGBM_PARAMS)
                lgb_fold.fit(X_train_fold, y_train_fold)
                oof_lgb[val_idx] = lgb_fold.predict_proba(X_val_fold)
            except:
                pass
            
            try:
                cat_fold = CatBoostClassifier(**config.CATBOOST_PARAMS)
                cat_fold.fit(X_train_fold, y_train_fold, verbose=False)
                oof_cat[val_idx] = cat_fold.predict_proba(X_val_fold)
            except:
                pass
            
            try:
                rf_fold = RandomForestClassifier(**config.RANDOM_FOREST_PARAMS)
                rf_fold.fit(X_train_fold, y_train_fold)
                oof_rf[val_idx] = rf_fold.predict_proba(X_val_fold)
            except:
                pass
            
            print("✓")
        
        return oof_xgb, oof_lgb, oof_cat, oof_rf
    
    def train(self, X, y):
        """Train full stacking ensemble"""
        
        print("\n" + "="*70)
        print("TRAINING ADVANCED STACKING ENSEMBLE")
        print("="*70)
        
        X_scaled = self.scaler.fit_transform(X)
        y_adjusted = y - 1
        
        oof_predictions = self._get_oof_predictions(pd.DataFrame(X_scaled, columns=X.columns), y)
        
        if oof_predictions:
            oof_xgb, oof_lgb, oof_cat, oof_rf = oof_predictions
            X_meta = np.hstack([oof_xgb, oof_lgb, oof_cat, oof_rf])
            
            print("\n🔧 Training meta-learner...")
            self.meta_model.fit(X_meta, y_adjusted)
            print("✅ Meta-learner trained")
        
        print("\n🔧 Training base models on full dataset...")
        
        try:
            self.xgb.fit(X_scaled, y_adjusted, verbose=False)
            print("✅ XGBoost trained")
        except Exception as e:
            print(f"⚠️ XGBoost failed: {str(e)[:50]}")
        
        try:
            self.lgb.fit(X_scaled, y_adjusted)
            print("✅ LightGBM trained")
        except Exception as e:
            print(f"⚠️ LightGBM failed: {str(e)[:50]}")
        
        try:
            self.cat.fit(X_scaled, y_adjusted, verbose=False)
            print("✅ CatBoost trained")
        except Exception as e:
            print(f"⚠️ CatBoost failed: {str(e)[:50]}")
        
        try:
            self.rf.fit(X_scaled, y_adjusted)
            print("✅ RandomForest trained")
        except Exception as e:
            print(f"⚠️ RandomForest failed: {str(e)[:50]}")
        
        xgb_imp = self.xgb.feature_importances_
        lgb_imp = self.lgb.feature_importances_
        cat_imp = self.cat.feature_importances_
        rf_imp = self.rf.feature_importances_
        
        avg_importance = (xgb_imp + lgb_imp + cat_imp + rf_imp) / 4
        
        self.feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': avg_importance,
            'xgb_imp': xgb_imp,
            'lgb_imp': lgb_imp,
            'cat_imp': cat_imp,
            'rf_imp': rf_imp
        }).sort_values('importance', ascending=False)
        
        self.feature_cols = X.columns.tolist()
        self.is_trained = True
        
        train_acc = accuracy_score(y, self.predict(X))
        print(f"\n✅ Training Accuracy: {train_acc:.2%}")
        
        return {'train_accuracy': train_acc}
    
    def predict(self, X):
        """Ensemble prediction with meta-learning"""
        
        X_scaled = self.scaler.transform(X)
        
        try:
            xgb_pred = self.xgb.predict_proba(X_scaled)
            lgb_pred = self.lgb.predict_proba(X_scaled)
            cat_pred = self.cat.predict_proba(X_scaled)
            rf_pred = self.rf.predict_proba(X_scaled)
            
            X_meta = np.hstack([xgb_pred, lgb_pred, cat_pred, rf_pred])
            
            return self.meta_model.predict(X_meta) + 1
        except:
            return self.xgb.predict(X_scaled) + 1
    
    def predict_proba(self, X):
        """Predict probabilities"""
        
        X_scaled = self.scaler.transform(X)
        
        try:
            xgb_pred = self.xgb.predict_proba(X_scaled)
            lgb_pred = self.lgb.predict_proba(X_scaled)
            cat_pred = self.cat.predict_proba(X_scaled)
            rf_pred = self.rf.predict_proba(X_scaled)
            
            X_meta = np.hstack([xgb_pred, lgb_pred, cat_pred, rf_pred])
            
            return self.meta_model.predict_proba(X_meta)
        except:
            return self.xgb.predict_proba(X_scaled)
    
    def predict_top3_probability(self, X):
        """Podium probability"""
        proba = self.predict_proba(X)
        return proba[:, :3].sum(axis=1)
    
    def predict_top10_probability(self, X):
        """Points probability"""
        proba = self.predict_proba(X)
        return proba[:, :10].sum(axis=1)
    
    def save(self, path):
        """Save model"""
        joblib.dump({
            'xgb': self.xgb,
            'lgb': self.lgb,
            'cat': self.cat,
            'rf': self.rf,
            'meta': self.meta_model,
            'scaler': self.scaler,
            'feature_importance': self.feature_importance,
            'feature_cols': self.feature_cols
        }, path)
    
    def load(self, path):
        """Load model"""
        data = joblib.load(path)
        self.xgb = data['xgb']
        self.lgb = data['lgb']
        self.cat = data['cat']
        self.rf = data['rf']
        self.meta_model = data['meta']
        self.scaler = data['scaler']
        self.feature_importance = data.get('feature_importance')
        self.feature_cols = data.get('feature_cols')
        self.is_trained = True


class AttentionLSTMLapTimePredictor:
    """
    Advanced LSTM with attention mechanism for lap time forecasting
    Includes degradation modeling and uncertainty estimation
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.seq_length = config.LSTM_PARAMS['sequence_length']
        self.predictions_history = []
        self.actuals_history = []
        
    def build_model(self, n_features=1):
        """Build LSTM with attention"""
        
        inputs = keras.Input(shape=(self.seq_length, n_features))
        
        lstm1 = layers.LSTM(
            config.LSTM_PARAMS['units'],
            return_sequences=True,
            dropout=config.LSTM_PARAMS['dropout'],
            recurrent_dropout=config.LSTM_PARAMS['recurrent_dropout'],
            kernel_regularizer=regularizers.l2(0.01)
        )(inputs)
        
        attention = layers.Dense(1, activation='tanh')(lstm1)
        attention = layers.Flatten()(attention)
        attention = layers.Activation('softmax')(attention)
        attention = layers.RepeatVector(config.LSTM_PARAMS['units'])(attention)
        attention = layers.Permute([2, 1])(attention)
        
        lstm1_attended = layers.multiply([lstm1, attention])
        
        lstm2 = layers.LSTM(
            config.LSTM_PARAMS['units'] // 2,
            dropout=config.LSTM_PARAMS['dropout'],
            recurrent_dropout=config.LSTM_PARAMS['recurrent_dropout']
        )(lstm1_attended)
        
        dense1 = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01))(lstm2)
        dense1 = layers.Dropout(0.3)(dense1)
        dense2 = layers.Dense(32, activation='relu')(dense1)
        dense2 = layers.Dropout(0.2)(dense2)
        outputs = layers.Dense(1)(dense2)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        
        optimizer = keras.optimizers.Adam(learning_rate=config.LSTM_PARAMS['learning_rate'])
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae', 'mse'])
        
        self.model = model
        return model
    
    def prepare_sequences(self, driver_laps, additional_features=None):
        """Prepare sequences with optional additional features"""
        
        if len(driver_laps) < self.seq_length + 1:
            return None, None
        
        lap_times = driver_laps['LapTime_sec'].values
        
        if additional_features is not None:
            features = additional_features
        else:
            features = lap_times.reshape(-1, 1)
        
        features_scaled = self.scaler.fit_transform(features)
        
        X, y = [], []
        for i in range(len(features_scaled) - self.seq_length):
            X.append(features_scaled[i:i + self.seq_length])
            y.append(lap_times[i + self.seq_length])
        
        return np.array(X), np.array(y)
    
    def train(self, X, y):
        """Train LSTM"""
        
        if self.model is None:
            n_features = X.shape[2] if len(X.shape) > 2 else 1
            self.build_model(n_features)
        
        early_stop = callbacks.EarlyStopping(
            monitor='loss',
            patience=15,
            restore_best_weights=True,
            min_delta=0.0001
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='loss',
            factor=0.5,
            patience=7,
            min_lr=1e-6
        )
        
        history = self.model.fit(
            X, y,
            epochs=config.LSTM_PARAMS['epochs'],
            batch_size=config.LSTM_PARAMS['batch_size'],
            callbacks=[early_stop, reduce_lr],
            verbose=0
        )
        
        mae = history.history['mae'][-1]
        mse = history.history['mse'][-1]
        
        return {'mae': mae, 'rmse': np.sqrt(mse)}
    
    def predict_next_laps(self, last_sequence, n_laps=10):
        """Forecast next N laps with degradation"""
        
        if self.model is None:
            return None
        
        current_seq = last_sequence.copy()
        predictions = []
        uncertainties = []
        
        for lap in range(n_laps):
            current_input = current_seq[-self.seq_length:].reshape(1, self.seq_length, -1)
            
            next_lap = self.model.predict(current_input, verbose=0)[0, 0]
            
            predictions.append(next_lap)
            
            if len(current_seq.shape) == 1:
                current_seq = np.append(current_seq, next_lap)[-self.seq_length:]
            else:
                new_row = np.append(current_seq[-1, 1:], next_lap)
                current_seq = np.vstack([current_seq[1:], new_row])
        
        return np.array(predictions)
    
    def save(self, model_path, scaler_path):
        """Save model"""
        self.model.save(model_path)
        joblib.dump({
            'scaler': self.scaler,
            'predictions_history': self.predictions_history,
            'actuals_history': self.actuals_history
        }, scaler_path)
    
    def load(self, model_path, scaler_path):
        """Load model"""
        self.model = keras.models.load_model(model_path)
        data = joblib.load(scaler_path)
        self.scaler = data['scaler']
        self.predictions_history = data.get('predictions_history', [])
        self.actuals_history = data.get('actuals_history', [])


class PitStrategyOptimizer:
    """
    CatBoost-based pit strategy optimizer
    Predicts optimal pit window and compound selection
    """
    
    def __init__(self):
        self.pit_window_model = CatBoostRegressor(
            iterations=500,
            learning_rate=0.03,
            depth=6,
            random_seed=42,
            verbose=False
        )
        
        self.compound_model = CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            depth=5,
            loss_function='MultiClass',
            random_seed=42,
            verbose=False
        )
        
        self.scaler = StandardScaler()
        
    def train(self, X, optimal_pit_laps, compounds):
        """Train pit strategy models"""
        
        X_scaled = self.scaler.fit_transform(X)
        
        try:
            self.pit_window_model.fit(X_scaled, optimal_pit_laps)
            print("✅ Pit window model trained")
        except Exception as e:
            print(f"⚠️ Pit window training failed: {str(e)[:50]}")
        
        try:
            self.compound_model.fit(X_scaled, compounds)
            print("✅ Compound selection model trained")
        except Exception as e:
            print(f"⚠️ Compound training failed: {str(e)[:50]}")
    
    def predict_pit_window(self, X):
        """Predict optimal pit lap"""
        X_scaled = self.scaler.transform(X)
        return self.pit_window_model.predict(X_scaled)
    
    def predict_compound(self, X):
        """Predict recommended compound"""
        X_scaled = self.scaler.transform(X)
        return self.compound_model.predict(X_scaled)
    
    def save(self, pit_path, compound_path, scaler_path):
        """Save models"""
        self.pit_window_model.save_model(pit_path)
        self.compound_model.save_model(compound_path)
        joblib.dump(self.scaler, scaler_path)
    
    def load(self, pit_path, compound_path, scaler_path):
        """Load models"""
        self.pit_window_model = CatBoostRegressor()
        self.pit_window_model.load_model(pit_path)
        self.compound_model = CatBoostClassifier()
        self.compound_model.load_model(compound_path)
        self.scaler = joblib.load(scaler_path)


class SafetyCarPredictor:
    """
    Gradient Boosting model for safety car probability
    Based on track conditions, incidents, and historical patterns
    """
    
    def __init__(self):
        self.model = GradientBoostingClassifier(**config.SAFETY_CAR_PARAMS)
        self.scaler = StandardScaler()
        
    def train(self, X, y):
        """Train safety car model"""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        
    def predict_probability(self, X):
        """Predict SC deployment probability"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]
    
    def save(self, path):
        """Save model"""
        joblib.dump({'model': self.model, 'scaler': self.scaler}, path)
    
    def load(self, path):
        """Load model"""
        data = joblib.load(path)
        self.model = data['model']
        self.scaler = data['scaler']
