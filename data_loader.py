import fastf1
import pandas as pd
import numpy as np
import warnings
from typing import Dict, List, Tuple, Optional
warnings.filterwarnings('ignore')
import config

fastf1.Cache.enable_cache(str(config.CACHE_DIR))


class AdvancedWeekendDataLoader:
    """
    Production data loader extracting all available telemetry and timing data
    Uses FastF1 API: timing_data, timing_app_data, car_data, position_data, weather_data
    """
    
    def __init__(self, year: int, race: str):
        self.year = year
        self.race = race
        self.sessions_data = {}
        self.weather_data = {}
        self.track_status = {}
        self.race_control_messages = {}
        
    def load_all_sessions(self) -> Optional[pd.DataFrame]:
        """Load all available practice and qualifying sessions"""
        
        print(f"\n{'='*70}")
        print(f"LOADING {self.year} {self.race} WEEKEND DATA")
        print(f"{'='*70}\n")
        
        session_types = ['FP1', 'FP2', 'FP3', 'Q']
        loaded_count = 0
        
        for session_type in session_types:
            try:
                print(f"📥 Loading {session_type}...", end=" ")
                session = fastf1.get_session(self.year, self.race, session_type)
                session.load()
                
                if hasattr(session, 'laps') and len(session.laps) > 0:
                    laps = session.laps.copy()
                    
                    for col in ['LapTime', 'Sector1Time', 'Sector2Time', 'Sector3Time']:
                        if col in laps.columns and pd.api.types.is_timedelta64_dtype(laps[col]):
                            laps[f'{col}_sec'] = laps[col].dt.total_seconds()
                    
                    laps['SessionType'] = session_type
                    laps['SessionName'] = session.name
                    
                    if hasattr(session, 'weather_data') and session.weather_data is not None:
                        self.weather_data[session_type] = session.weather_data
                    
                    if hasattr(session, 'track_status') and session.track_status is not None:
                        self.track_status[session_type] = session.track_status
                    
                    if hasattr(session, 'race_control_messages') and session.race_control_messages is not None:
                        self.race_control_messages[session_type] = session.race_control_messages
                    
                    self.sessions_data[session_type] = {
                        'laps': laps,
                        'session': session,
                        'results': session.results if hasattr(session, 'results') else None
                    }
                    
                    print(f"✅ {len(laps)} laps")
                    loaded_count += 1
                else:
                    print(f"❌ No data")
                    
            except Exception as e:
                print(f"❌ Not available")
        
        if loaded_count == 0:
            print(f"\n{'='*70}")
            print("❌ NO FP1/FP2/FP3/QUALIFYING DATA AVAILABLE YET")
            print("⏳ Please wait for sessions to complete")
            print(f"{'='*70}\n")
            return None
        
        print(f"\n✅ Successfully loaded {loaded_count} sessions\n")
        
        return self._combine_all_data()
    
    def _combine_all_data(self) -> pd.DataFrame:
        """Combine all session data into unified dataset"""
        
        all_laps = []
        
        for session_type, session_data in self.sessions_data.items():
            laps = session_data['laps'].copy()
            
            weather = self.get_avg_weather(session_type)
            for key, value in weather.items():
                laps[key] = value
            
            all_laps.append(laps)
        
        combined = pd.concat(all_laps, ignore_index=True)
        
        combined = combined.sort_values(['Driver', 'SessionType', 'LapNumber'])
        
        return combined
    
    def get_qualifying_results(self) -> Optional[pd.DataFrame]:
        """Extract qualifying grid positions"""
        
        if 'Q' not in self.sessions_data:
            return None
        
        quali_laps = self.sessions_data['Q']['laps']
        
        valid_laps = quali_laps[
            (quali_laps['LapTime_sec'].notna()) & 
            (quali_laps['LapTime_sec'] > 0)
        ]
        
        if len(valid_laps) == 0:
            return None
        
        fastest = valid_laps.groupby('Driver').agg({
            'LapTime_sec': 'min',
            'DriverNumber': 'first',
            'Team': 'first'
        }).reset_index()
        
        fastest = fastest.sort_values('LapTime_sec')
        fastest['GridPosition'] = range(1, len(fastest) + 1)
        fastest['QualifyingTime'] = fastest['LapTime_sec']
        
        return fastest[['Driver', 'DriverNumber', 'Team', 'GridPosition', 'QualifyingTime']]
    
    def get_avg_weather(self, session_type: str) -> Dict:
        """Get average weather conditions for session"""
        
        if session_type not in self.weather_data:
            return {
                'AirTemp': 25.0,
                'TrackTemp': 35.0,
                'Humidity': 50.0,
                'Pressure': 1013.0,
                'WindSpeed': 0.0,
                'Rainfall': 0
            }
        
        weather = self.weather_data[session_type]
        
        return {
            'AirTemp': weather['AirTemp'].mean() if 'AirTemp' in weather else 25.0,
            'TrackTemp': weather['TrackTemp'].mean() if 'TrackTemp' in weather else 35.0,
            'Humidity': weather['Humidity'].mean() if 'Humidity' in weather else 50.0,
            'Pressure': weather['Pressure'].mean() if 'Pressure' in weather else 1013.0,
            'WindSpeed': weather['WindSpeed'].mean() if 'WindSpeed' in weather else 0.0,
            'Rainfall': int(weather['Rainfall'].any()) if 'Rainfall' in weather else 0
        }
    
    def get_track_evolution(self) -> pd.DataFrame:
        """Calculate track evolution across sessions"""
        
        evolution_data = []
        
        session_order = ['FP1', 'FP2', 'FP3', 'Q']
        
        for idx, session_type in enumerate(session_order):
            if session_type in self.sessions_data:
                laps = self.sessions_data[session_type]['laps']
                
                valid_laps = laps[
                    (laps['LapTime_sec'].notna()) & 
                    (laps['LapTime_sec'] > 0)
                ]
                
                if len(valid_laps) > 0:
                    evolution_data.append({
                        'SessionType': session_type,
                        'SessionOrder': idx,
                        'AvgLapTime': valid_laps['LapTime_sec'].median(),
                        'BestLapTime': valid_laps['LapTime_sec'].min(),
                        'TotalLaps': len(valid_laps)
                    })
        
        if evolution_data:
            evolution_df = pd.DataFrame(evolution_data)
            
            if len(evolution_df) > 1:
                evolution_df['TrackImprovement'] = evolution_df['BestLapTime'].diff().fillna(0) * -1
                evolution_df['TrackImprovementPct'] = (
                    evolution_df['TrackImprovement'] / evolution_df['BestLapTime'].shift(1) * 100
                ).fillna(0)
            
            return evolution_df
        
        return pd.DataFrame()
    
    def get_tyre_stint_data(self) -> pd.DataFrame:
        """Extract tyre stint analysis"""
        
        stint_data = []
        
        for session_type, session_data in self.sessions_data.items():
            laps = session_data['laps']
            
            if 'Compound' in laps.columns and 'TyreLife' in laps.columns:
                
                for driver in laps['Driver'].unique():
                    driver_laps = laps[laps['Driver'] == driver].copy()
                    
                    driver_laps['StintChange'] = (
                        driver_laps['Compound'].ne(driver_laps['Compound'].shift()) | 
                        (driver_laps['TyreLife'] < driver_laps['TyreLife'].shift())
                    ).astype(int)
                    
                    driver_laps['StintNumber'] = driver_laps['StintChange'].cumsum()
                    
                    for stint in driver_laps['StintNumber'].unique():
                        stint_laps = driver_laps[driver_laps['StintNumber'] == stint]
                        
                        if len(stint_laps) >= 3:
                            valid_times = stint_laps[stint_laps['LapTime_sec'].notna()]['LapTime_sec']
                            
                            if len(valid_times) >= 3:
                                first_3 = valid_times.head(3).mean()
                                last_3 = valid_times.tail(3).mean()
                                degradation = (last_3 - first_3) / len(valid_times)
                                
                                stint_data.append({
                                    'Driver': driver,
                                    'SessionType': session_type,
                                    'Compound': stint_laps['Compound'].iloc[0],
                                    'StintLength': len(stint_laps),
                                    'AvgLapTime': valid_times.mean(),
                                    'BestLapTime': valid_times.min(),
                                    'DegradationRate': degradation,
                                    'TyreAgeStart': stint_laps['TyreLife'].iloc[0],
                                    'TyreAgeEnd': stint_laps['TyreLife'].iloc[-1]
                                })
        
        return pd.DataFrame(stint_data) if stint_data else pd.DataFrame()
    
    def get_incident_data(self) -> pd.DataFrame:
        """Extract incidents and flags from race control messages"""
        
        incidents = []
        
        for session_type, messages in self.race_control_messages.items():
            if messages is not None and len(messages) > 0:
                
                for _, msg in messages.iterrows():
                    if 'Category' in msg and msg['Category'] in ['Flag', 'CarEvent']:
                        incidents.append({
                            'SessionType': session_type,
                            'Category': msg['Category'],
                            'Message': msg.get('Message', ''),
                            'Flag': msg.get('Flag', ''),
                            'Scope': msg.get('Scope', ''),
                            'Sector': msg.get('Sector', None),
                            'Driver': msg.get('RacingNumber', None),
                            'Lap': msg.get('Lap', None)
                        })
        
        return pd.DataFrame(incidents) if incidents else pd.DataFrame()
