import pandas as pd
import numpy as np
from typing import Dict
import warnings
warnings.filterwarnings('ignore')

class ProductionFeatureEngine:
    """Enhanced feature engineering with 80+ features including ELO ratings"""
    
    def __init__(self):
        self.driver_elo = {}
        self.team_elo = {}
        self.historical_stats = {}
    
    def create_comprehensive_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return None
        
        print(f"\n{'='*70}")
        print("ENHANCED FEATURE ENGINEERING WITH ELO RATINGS")
        print(f"{'='*70}\n")
        
        df = df.copy()
        df = df.sort_values(['Driver', 'SessionType', 'LapNumber'])
        
        # Initialize ELO ratings
        self._initialize_elo_ratings(df)
        
        features_list = []
        drivers = df['Driver'].unique()
        
        for idx, driver in enumerate(drivers, 1):
            print(f"Processing {driver} ({idx}/{len(drivers)})...", end=" ")
            driver_data = df[df['Driver'] == driver].copy()
            
            driver_features = self._extract_driver_features(driver_data)
            
            # Add ELO ratings
            driver_features['driver_elo'] = self.driver_elo.get(driver, 1500)
            team = driver_data['Team'].iloc[0]
            driver_features['team_elo'] = self.team_elo.get(team, 1500)
            driver_features['combined_elo'] = (
                0.35 * driver_features['driver_elo'] + 
                0.65 * driver_features['team_elo']
            )
            
            print("✓")
            features_list.append(driver_features)
        
        features_df = pd.DataFrame(features_list)
        
        # Add relative performance features
        features_df = self._add_relative_features(features_df)
        
        print(f"\n✅ Created {len(features_df.columns)} features\n")
        
        return features_df
    
    def _initialize_elo_ratings(self, df: pd.DataFrame):
        """Initialize ELO ratings based on recent performance [web:26][web:29]"""
        # Simple ELO initialization based on qualifying performance
        for driver in df['Driver'].unique():
            driver_data = df[df['Driver'] == driver]
            
            if 'Position' in driver_data.columns:
                avg_pos = driver_data['Position'].mean()
                # Convert position to ELO (better position = higher ELO)
                self.driver_elo[driver] = 1500 + (11 - avg_pos) * 50
            else:
                self.driver_elo[driver] = 1500
        
        for team in df['Team'].unique():
            team_data = df[df['Team'] == team]
            
            if 'Position' in team_data.columns:
                avg_pos = team_data['Position'].mean()
                self.team_elo[team] = 1500 + (11 - avg_pos) * 60
            else:
                self.team_elo[team] = 1500
    
    def _add_relative_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Add relative performance vs field [web:24]"""
        
        # Relative pace features
        if 'best_lap_time' in features_df.columns:
            field_best = features_df['best_lap_time'].min()
            features_df['gap_to_fastest'] = features_df['best_lap_time'] - field_best
            features_df['pace_percentile'] = features_df['best_lap_time'].rank(pct=True)
        
        # Relative consistency
        if 'lap_time_std' in features_df.columns:
            features_df['consistency_rank'] = features_df['lap_time_std'].rank()
            features_df['consistency_percentile'] = features_df['lap_time_std'].rank(pct=True)
        
        # Relative ELO
        if 'combined_elo' in features_df.columns:
            features_df['elo_rank'] = features_df['combined_elo'].rank(ascending=False)
            features_df['elo_gap_to_leader'] = features_df['combined_elo'].max() - features_df['combined_elo']
        
        # Team performance variance
        if 'Team' in features_df.columns and 'best_lap_time' in features_df.columns:
            team_avg = features_df.groupby('Team')['best_lap_time'].transform('mean')
            features_df['gap_to_teammate'] = features_df['best_lap_time'] - team_avg
        
        return features_df
    
    def _extract_driver_features(self, driver_data: pd.DataFrame) -> Dict:
        """Extract comprehensive driver features"""
        features = {
            'Driver': driver_data['Driver'].iloc[0],
            'DriverNumber': driver_data['DriverNumber'].iloc[0] if 'DriverNumber' in driver_data.columns else 0,
            'Team': driver_data['Team'].iloc[0] if 'Team' in driver_data.columns else 'Unknown'
        }
        
        valid_laps = driver_data[
            (driver_data['LapTime_sec'].notna()) &
            (driver_data['LapTime_sec'] > 0) &
            (driver_data['LapTime_sec'] < 200)
        ].copy()
        
        if len(valid_laps) < 3:
            return self._create_default_features(features)
        
        clean_laps = self._remove_outliers(valid_laps)
        
        # Core features
        features.update(self._pace_features(clean_laps))
        features.update(self._consistency_features(clean_laps))
        features.update(self._sector_features(clean_laps))
        features.update(self._tyre_features(driver_data))
        features.update(self._speed_features(clean_laps))
        features.update(self._session_features(driver_data))
        features.update(self._degradation_features(clean_laps))
        features.update(self._advanced_pace_features(clean_laps))
        features.update(self._race_simulation_features(driver_data))
        
        # New: Race craft features [web:24]
        features.update(self._race_craft_features(driver_data))
        
        return features
    
    def _race_craft_features(self, driver_data: pd.DataFrame) -> Dict:
        """Race craft and overtaking ability features [web:24]"""
        features = {
            'position_variance': 0.0,
            'overtakes_completed': 0,
            'position_improvement_rate': 0.0,
            'traffic_management_score': 0.0
        }
        
        if 'Position' in driver_data.columns:
            positions = driver_data['Position'].dropna()
            if len(positions) > 1:
                features['position_variance'] = float(positions.var())
                features['position_improvement_rate'] = float(
                    (positions.iloc[0] - positions.iloc[-1]) / len(positions)
                )
                
                # Count position changes
                position_changes = (positions.diff() != 0).sum()
                features['overtakes_completed'] = int(position_changes)
        
        # Traffic management (lap time consistency in traffic)
        if 'LapTime_sec' in driver_data.columns and 'IsPersonalBest' in driver_data.columns:
            traffic_laps = driver_data[driver_data['IsPersonalBest'] == False]
            if len(traffic_laps) > 0:
                traffic_std = traffic_laps['LapTime_sec'].std()
                clean_std = driver_data[driver_data['IsPersonalBest'] == True]['LapTime_sec'].std()
                if clean_std > 0:
                    features['traffic_management_score'] = float(clean_std / (traffic_std + 0.01))
        
        return features
    
    def _remove_outliers(self, laps: pd.DataFrame) -> pd.DataFrame:
        """Remove outliers using IQR method"""
        if len(laps) < 5:
            return laps
        
        q1 = laps['LapTime_sec'].quantile(0.25)
        q3 = laps['LapTime_sec'].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        
        clean = laps[(laps['LapTime_sec'] >= lower) & (laps['LapTime_sec'] <= upper)]
        return clean if len(clean) >= 3 else laps
    
    def _pace_features(self, laps: pd.DataFrame) -> Dict:
        """Pace-related features"""
        lap_times = laps['LapTime_sec'].values
        
        return {
            'best_lap_time': float(np.min(lap_times)),
            'median_lap_time': float(np.median(lap_times)),
            'mean_lap_time': float(np.mean(lap_times)),
            'p10_lap_time': float(np.percentile(lap_times, 10)),
            'p90_lap_time': float(np.percentile(lap_times, 90)),
            'lap_time_range': float(np.max(lap_times) - np.min(lap_times)),
            'total_valid_laps': int(len(laps))
        }
    
    def _consistency_features(self, laps: pd.DataFrame) -> Dict:
        """Consistency metrics"""
        lap_times = laps['LapTime_sec'].values
        std = np.std(lap_times)
        mean = np.mean(lap_times)
        
        lap_diffs = np.diff(lap_times) if len(lap_times) > 1 else np.array([0])
        
        return {
            'lap_time_std': float(std),
            'lap_time_cv': float(std / mean) if mean > 0 else 0.0,
            'pace_stability_score': float(1 / (std + 0.01)),
            'lap_to_lap_variation': float(np.std(lap_diffs)),
            'consistency_index': float(1 - (std / mean)) if mean > 0 else 0.0,
            'max_lap_delta': float(np.max(np.abs(lap_diffs))) if len(lap_diffs) > 0 else 0.0
        }
    
    def _sector_features(self, laps: pd.DataFrame) -> Dict:
        """Sector time analysis"""
        features = {}
        
        for sector in range(1, 4):
            col = f'Sector{sector}Time_sec'
            if col in laps.columns:
                sector_data = laps[laps[col].notna()][col]
                if len(sector_data) > 0:
                    features[f'sector{sector}_best'] = float(sector_data.min())
                    features[f'sector{sector}_mean'] = float(sector_data.mean())
                    features[f'sector{sector}_std'] = float(sector_data.std())
                    features[f'sector{sector}_p10'] = float(sector_data.quantile(0.1))
                else:
                    for metric in ['best', 'mean', 'std', 'p10']:
                        features[f'sector{sector}_{metric}'] = 0.0
            else:
                for metric in ['best', 'mean', 'std', 'p10']:
                    features[f'sector{sector}_{metric}'] = 0.0
        
        # Sector balance
        if all(features.get(f'sector{i}_best', 0) > 0 for i in range(1, 4)):
            features['sector_balance'] = float(np.std([
                features['sector1_best'],
                features['sector2_best'],
                features['sector3_best']
            ]))
            
            total_sector_time = sum([features[f'sector{i}_best'] for i in range(1, 4)])
            for i in range(1, 4):
                features[f'sector{i}_contribution_%'] = float(
                    (features[f'sector{i}_best'] / total_sector_time) * 100
                )
        else:
            features['sector_balance'] = 0.0
            for i in range(1, 4):
                features[f'sector{i}_contribution_%'] = 0.0
        
        return features
    
    def _tyre_features(self, driver_data: pd.DataFrame) -> Dict:
        """Tyre strategy and degradation"""
        features = {
            'soft_laps': 0,
            'medium_laps': 0,
            'hard_laps': 0,
            'avg_tyre_life': 0.0,
            'max_tyre_life': 0.0,
            'tyre_deg_rate': 0.0,
            'compound_changes': 0
        }
        
        if 'Compound' in driver_data.columns:
            compound_counts = driver_data['Compound'].value_counts()
            features['soft_laps'] = int(compound_counts.get('SOFT', 0))
            features['medium_laps'] = int(compound_counts.get('MEDIUM', 0))
            features['hard_laps'] = int(compound_counts.get('HARD', 0))
            features['compound_changes'] = int((driver_data['Compound'] != driver_data['Compound'].shift()).sum())
        
        if 'TyreLife' in driver_data.columns:
            tyre_life = driver_data[driver_data['TyreLife'].notna()]['TyreLife']
            if len(tyre_life) > 0:
                features['avg_tyre_life'] = float(tyre_life.mean())
                features['max_tyre_life'] = float(tyre_life.max())
        
        # Calculate degradation
        if all(col in driver_data.columns for col in ['Compound', 'TyreLife', 'LapTime_sec']):
            for compound in ['SOFT', 'MEDIUM', 'HARD']:
                compound_laps = driver_data[
                    (driver_data['Compound'] == compound) &
                    (driver_data['LapTime_sec'].notna()) &
                    (driver_data['LapTime_sec'] > 0)
                ].copy()
                
                if len(compound_laps) >= 5:
                    compound_laps = compound_laps.sort_values('TyreLife')
                    valid_times = compound_laps['LapTime_sec']
                    
                    if len(valid_times) >= 5:
                        first_3 = valid_times.head(3).mean()
                        last_3 = valid_times.tail(3).mean()
                        deg_rate = (last_3 - first_3) / len(valid_times)
                        features['tyre_deg_rate'] = max(features['tyre_deg_rate'], float(deg_rate))
        
        return features
    
    def _speed_features(self, laps: pd.DataFrame) -> Dict:
        """Speed trap analysis"""
        features = {}
        speed_cols = ['SpeedI1', 'SpeedI2', 'SpeedFL', 'SpeedST']
        
        for col in speed_cols:
            if col in laps.columns:
                speed_data = laps[laps[col].notna()][col]
                if len(speed_data) > 0:
                    features[f'{col}_max'] = float(speed_data.max())
                    features[f'{col}_mean'] = float(speed_data.mean())
                    features[f'{col}_std'] = float(speed_data.std())
                else:
                    for metric in ['max', 'mean', 'std']:
                        features[f'{col}_{metric}'] = 0.0
            else:
                for metric in ['max', 'mean', 'std']:
                    features[f'{col}_{metric}'] = 0.0
        
        if all(features.get(f'{col}_max', 0) > 0 for col in speed_cols):
            features['overall_max_speed'] = float(max([features[f'{col}_max'] for col in speed_cols]))
            features['speed_consistency'] = float(np.mean([features[f'{col}_std'] for col in speed_cols]))
        else:
            features['overall_max_speed'] = 0.0
            features['speed_consistency'] = 0.0
        
        return features
    
    def _session_features(self, driver_data: pd.DataFrame) -> Dict:
        """Session progression analysis"""
        features = {
            'fp1_laps': 0,
            'fp2_laps': 0,
            'fp3_laps': 0,
            'quali_laps': 0,
            'total_sessions': 0,
            'pace_improvement': 0.0,
            'fp2_long_run_laps': 0
        }
        
        if 'SessionType' not in driver_data.columns:
            return features
        
        for session in ['FP1', 'FP2', 'FP3', 'Q']:
            session_laps = driver_data[driver_data['SessionType'] == session]
            count = len(session_laps)
            features[f'{session.lower()}_laps'] = int(count)
            features['total_sessions'] += (count > 0)
        
        # FP2 long run analysis
        fp2_data = driver_data[
            (driver_data['SessionType'] == 'FP2') &
            (driver_data['LapTime_sec'].notna()) &
            (driver_data['LapTime_sec'] > 0)
        ]
        
        if len(fp2_data) >= 5:
            consecutive = (fp2_data['LapNumber'].diff().fillna(1) == 1).sum()
            features['fp2_long_run_laps'] = int(consecutive)
        
        # Pace improvement across sessions
        session_times = []
        for session in ['FP1', 'FP2', 'FP3', 'Q']:
            session_laps = driver_data[
                (driver_data['SessionType'] == session) &
                (driver_data['LapTime_sec'].notna()) &
                (driver_data['LapTime_sec'] > 0)
            ]
            
            if len(session_laps) > 0:
                session_times.append(session_laps['LapTime_sec'].min())
        
        if len(session_times) > 1:
            features['pace_improvement'] = float(session_times[0] - session_times[-1])
        
        return features
    
    def _degradation_features(self, laps: pd.DataFrame) -> Dict:
        """Tyre degradation modeling"""
        features = {
            'early_stint_pace': 0.0,
            'late_stint_pace': 0.0,
            'degradation_slope': 0.0,
            'stint_pace_drop_%': 0.0
        }
        
        if len(laps) < 10:
            return features
        
        laps_sorted = laps.sort_values('LapNumber')
        lap_times = laps_sorted['LapTime_sec'].values
        
        if len(lap_times) >= 10:
            early_stint = lap_times[:5].mean()
            late_stint = lap_times[-5:].mean()
            
            features['early_stint_pace'] = float(early_stint)
            features['late_stint_pace'] = float(late_stint)
            features['degradation_slope'] = float((late_stint - early_stint) / len(lap_times))
            features['stint_pace_drop_%'] = float(((late_stint - early_stint) / early_stint) * 100) if early_stint > 0 else 0.0
        
        return features
    
    def _advanced_pace_features(self, laps: pd.DataFrame) -> Dict:
        """Advanced statistical features"""
        lap_times = laps['LapTime_sec'].values
        
        features = {
            'p25_lap_time': float(np.percentile(lap_times, 25)),
            'p75_lap_time': float(np.percentile(lap_times, 75)),
            'iqr_lap_time': 0.0,
            'skewness': 0.0
        }
        
        p25 = features['p25_lap_time']
        p75 = features['p75_lap_time']
        features['iqr_lap_time'] = float(p75 - p25)
        
        # Calculate skewness
        if len(lap_times) >= 3:
            mean = np.mean(lap_times)
            std = np.std(lap_times)
            if std > 0:
                features['skewness'] = float(np.mean(((lap_times - mean) / std) ** 3))
        
        return features
    
    def _race_simulation_features(self, driver_data: pd.DataFrame) -> Dict:
        """Race pace simulation"""
        features = {
            'race_pace_estimate': 0.0,
            'optimal_stint_length': 0,
            'total_race_laps': 0
        }
        
        # FP2 race simulation
        fp2_race_sim = driver_data[
            (driver_data['SessionType'] == 'FP2') &
            (driver_data['LapTime_sec'].notna()) &
            (driver_data['LapTime_sec'] > 0)
        ]
        
        if len(fp2_race_sim) >= 5:
            features['race_pace_estimate'] = float(fp2_race_sim['LapTime_sec'].median())
            features['optimal_stint_length'] = int(len(fp2_race_sim))
        
        features['total_race_laps'] = int(len(driver_data))
        
        return features
    
    def _create_default_features(self, base_features: Dict) -> Dict:
        """Create default feature set for drivers with insufficient data"""
        default_features = base_features.copy()
        
        # Default values for all features
        default_values = {
            'best_lap_time': 999.0, 'median_lap_time': 999.0, 'mean_lap_time': 999.0,
            'p10_lap_time': 999.0, 'p90_lap_time': 999.0, 'lap_time_range': 0.0,
            'total_valid_laps': 0, 'lap_time_std': 0.0, 'lap_time_cv': 0.0,
            'pace_stability_score': 0.0, 'lap_to_lap_variation': 0.0, 'consistency_index': 0.0,
            'max_lap_delta': 0.0, 'sector1_best': 0.0, 'sector1_mean': 0.0, 'sector1_std': 0.0, 'sector1_p10': 0.0,
            'sector2_best': 0.0, 'sector2_mean': 0.0, 'sector2_std': 0.0, 'sector2_p10': 0.0,
            'sector3_best': 0.0, 'sector3_mean': 0.0, 'sector3_std': 0.0, 'sector3_p10': 0.0,
            'sector_balance': 0.0, 'sector1_contribution_%': 0.0, 'sector2_contribution_%': 0.0, 'sector3_contribution_%': 0.0,
            'soft_laps': 0, 'medium_laps': 0, 'hard_laps': 0, 'avg_tyre_life': 0.0,
            'max_tyre_life': 0.0, 'tyre_deg_rate': 0.0, 'compound_changes': 0,
            'SpeedI1_max': 0.0, 'SpeedI1_mean': 0.0, 'SpeedI1_std': 0.0,
            'SpeedI2_max': 0.0, 'SpeedI2_mean': 0.0, 'SpeedI2_std': 0.0,
            'SpeedFL_max': 0.0, 'SpeedFL_mean': 0.0, 'SpeedFL_std': 0.0,
            'SpeedST_max': 0.0, 'SpeedST_mean': 0.0, 'SpeedST_std': 0.0,
            'overall_max_speed': 0.0, 'speed_consistency': 0.0,
            'fp1_laps': 0, 'fp2_laps': 0, 'fp3_laps': 0, 'quali_laps': 0,
            'total_sessions': 0, 'pace_improvement': 0.0, 'fp2_long_run_laps': 0,
            'early_stint_pace': 0.0, 'late_stint_pace': 0.0, 'degradation_slope': 0.0, 'stint_pace_drop_%': 0.0,
            'p25_lap_time': 999.0, 'p75_lap_time': 999.0, 'iqr_lap_time': 0.0, 'skewness': 0.0,
            'race_pace_estimate': 0.0, 'optimal_stint_length': 0, 'total_race_laps': 0,
            'position_variance': 0.0, 'overtakes_completed': 0, 'position_improvement_rate': 0.0,
            'traffic_management_score': 0.0
        }
        
        default_features.update(default_values)
        return default_features
