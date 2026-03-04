import fastf1
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class F1LiveTracker:
    def __init__(self):
        try:
            fastf1.Cache.enable_cache('cache')
        except:
            pass
        self.session = None
        self.laps = None
        self.results = None
        
    def connect_live_race(self, year=2025, event='Abu Dhabi'):
        """Connect to race - tries multiple methods"""
        try:
            # Method 1: Try Race session
            print(f"Attempting to load {year} {event} Race...")
            self.session = fastf1.get_session(year, event, 'Race')
            
            # Try loading with all options
            try:
                self.session.load(laps=True, telemetry=False, weather=False, messages=False)
            except:
                # If that fails, try minimal load
                try:
                    self.session.load()
                except:
                    # Last resort - try different session name
                    self.session = fastf1.get_session(year, event, 'R')
                    self.session.load()
            
            # Check if we have lap data
            if hasattr(self.session, 'laps') and self.session.laps is not None and len(self.session.laps) > 0:
                self.laps = self.session.laps
                self.results = self.session.results if hasattr(self.session, 'results') else None
                return True, f"✅ Connected: {event} GP {year} ({len(self.laps)} laps loaded)"
            else:
                # Try to use results if laps aren't available
                if hasattr(self.session, 'results') and self.session.results is not None:
                    self.results = self.session.results
                    return True, f"✅ Connected: {event} GP {year} (Results available)"
                else:
                    return False, "⚠️ Session loaded but no data available yet. Race may not have started."
                    
        except Exception as e:
            error_msg = str(e)
            
            # Check if it's a "not started" error
            if "not been loaded" in error_msg or "No data" in error_msg:
                return False, f"⏳ Race hasn't started yet or data not available. Try again in a few minutes."
            else:
                return False, f"❌ Connection error: {error_msg[:100]}"
    
    def get_live_standings(self):
        """Get current race positions"""
        # Try laps first
        if self.laps is not None and len(self.laps) > 0:
            try:
                # Get the most recent lap for each driver
                standings_data = []
                
                for driver in self.laps['Driver'].unique():
                    driver_laps = self.laps[self.laps['Driver'] == driver]
                    if len(driver_laps) == 0:
                        continue
                    
                    latest_lap = driver_laps.iloc[-1]
                    
                    standings_data.append({
                        'Driver': driver,
                        'Position': int(latest_lap['Position']) if pd.notna(latest_lap['Position']) else 99,
                        'LapNumber': int(latest_lap['LapNumber']) if pd.notna(latest_lap['LapNumber']) else 0,
                        'Compound': latest_lap['Compound'] if pd.notna(latest_lap['Compound']) else 'UNKNOWN',
                        'TyreLife': int(latest_lap['TyreLife']) if pd.notna(latest_lap['TyreLife']) else 0,
                        'LapTime': latest_lap['LapTime'].total_seconds() if pd.notna(latest_lap['LapTime']) else 0
                    })
                
                if standings_data:
                    df = pd.DataFrame(standings_data)
                    df = df.sort_values('Position')
                    return df
            except Exception as e:
                print(f"Error getting standings from laps: {e}")
        
        # Fallback to results
        if self.results is not None and len(self.results) > 0:
            try:
                standings = self.results[['Abbreviation', 'Position', 'TeamName']].copy()
                standings.columns = ['Driver', 'Position', 'Team']
                standings['LapNumber'] = 0
                standings['Compound'] = 'UNKNOWN'
                standings['TyreLife'] = 0
                standings['LapTime'] = 0
                standings = standings.sort_values('Position')
                return standings
            except Exception as e:
                print(f"Error getting standings from results: {e}")
        
        return None
    
    def get_pit_stop_data(self):
        """Detect pit stops from tire compound changes"""
        if self.laps is None or len(self.laps) == 0:
            return None
        
        try:
            pit_stops = []
            
            for driver in self.laps['Driver'].unique():
                driver_laps = self.laps[self.laps['Driver'] == driver].sort_values('LapNumber')
                
                prev_compound = None
                for idx, lap in driver_laps.iterrows():
                    current_compound = lap['Compound']
                    
                    if pd.notna(current_compound) and prev_compound and current_compound != prev_compound:
                        pit_stops.append({
                            'Driver': driver,
                            'Lap': int(lap['LapNumber']),
                            'FromTire': prev_compound,
                            'ToTire': current_compound,
                            'TireAge': int(lap['TyreLife']) if pd.notna(lap['TyreLife']) else 0
                        })
                    
                    if pd.notna(current_compound):
                        prev_compound = current_compound
            
            if pit_stops:
                return pd.DataFrame(pit_stops).sort_values('Lap', ascending=False)
        except Exception as e:
            print(f"Error getting pit stops: {e}")
        
        return None
    
    def get_driver_championship_points(self):
        """Championship standings going into Abu Dhabi"""
        championship_standings = {
            'NOR': {'name': 'Lando Norris', 'points': 408, 'team': 'McLaren'},
            'VER': {'name': 'Max Verstappen', 'points': 396, 'team': 'Red Bull'},
            'PIA': {'name': 'Oscar Piastri', 'points': 392, 'team': 'McLaren'},
            'LEC': {'name': 'Charles Leclerc', 'points': 238, 'team': 'Ferrari'},
            'SAI': {'name': 'Carlos Sainz', 'points': 225, 'team': 'Ferrari'},
            'RUS': {'name': 'George Russell', 'points': 245, 'team': 'Mercedes'},
            'HAM': {'name': 'Lewis Hamilton', 'points': 200, 'team': 'Mercedes'},
            'PER': {'name': 'Sergio Perez', 'points': 150, 'team': 'Red Bull'},
            'ALO': {'name': 'Fernando Alonso', 'points': 75, 'team': 'Aston Martin'},
            'STR': {'name': 'Lance Stroll', 'points': 25, 'team': 'Aston Martin'},
        }
        
        standings = self.get_live_standings()
        points_map = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
        
        updated_standings = []
        
        for driver_code, driver_info in championship_standings.items():
            current_position = 99
            race_points = 0
            
            if standings is not None:
                driver_row = standings[standings['Driver'] == driver_code]
                if len(driver_row) > 0:
                    current_position = int(driver_row.iloc[0]['Position'])
                    race_points = points_map.get(current_position, 0)
            
            updated_standings.append({
                'Driver': driver_info['name'],
                'Code': driver_code,
                'Team': driver_info['team'],
                'PreRacePoints': driver_info['points'],
                'CurrentPosition': current_position,
                'PotentialPoints': race_points,
                'ProjectedTotal': driver_info['points'] + race_points
            })
        
        return pd.DataFrame(updated_standings).sort_values('ProjectedTotal', ascending=False)
    
    def get_fastest_laps(self):
        """Get fastest lap by each driver"""
        if self.laps is None or len(self.laps) == 0:
            return None
        
        try:
            fastest_laps_data = []
            
            for driver in self.laps['Driver'].unique():
                driver_laps = self.laps[self.laps['Driver'] == driver]
                valid_laps = driver_laps[driver_laps['LapTime'].notna()]
                
                if len(valid_laps) > 0:
                    fastest = valid_laps.loc[valid_laps['LapTime'].idxmin()]
                    fastest_laps_data.append({
                        'Driver': driver,
                        'LapTime': fastest['LapTime'],
                        'LapTime_Seconds': fastest['LapTime'].total_seconds(),
                        'LapNumber': int(fastest['LapNumber']),
                        'Compound': fastest['Compound'] if pd.notna(fastest['Compound']) else 'UNKNOWN'
                    })
            
            if fastest_laps_data:
                df = pd.DataFrame(fastest_laps_data)
                return df.sort_values('LapTime_Seconds')
        except Exception as e:
            print(f"Error getting fastest laps: {e}")
        
        return None
    
    def get_overtakes(self):
        """Detect overtakes from position changes"""
        if self.laps is None or len(self.laps) == 0:
            return None
        
        try:
            overtakes = []
            max_lap = int(self.laps['LapNumber'].max())
            
            for lap_num in range(2, min(max_lap + 1, 60)):
                prev_lap = self.laps[self.laps['LapNumber'] == lap_num - 1][['Driver', 'Position']].copy()
                curr_lap = self.laps[self.laps['LapNumber'] == lap_num][['Driver', 'Position']].copy()
                
                if len(prev_lap) == 0 or len(curr_lap) == 0:
                    continue
                
                merged = curr_lap.merge(prev_lap, on='Driver', suffixes=('_curr', '_prev'))
                
                for idx, row in merged.iterrows():
                    if pd.notna(row['Position_curr']) and pd.notna(row['Position_prev']):
                        pos_change = row['Position_prev'] - row['Position_curr']
                        if pos_change > 0:
                            overtakes.append({
                                'Lap': lap_num,
                                'Driver': row['Driver'],
                                'PositionsGained': int(pos_change),
                                'OldPosition': int(row['Position_prev']),
                                'NewPosition': int(row['Position_curr'])
                            })
            
            if overtakes:
                return pd.DataFrame(overtakes).sort_values('Lap', ascending=False).head(20)
        except Exception as e:
            print(f"Error getting overtakes: {e}")
        
        return None

# Quick test
if __name__ == "__main__":
    print("Testing F1 Live Tracker...")
    tracker = F1LiveTracker()
    success, msg = tracker.connect_live_race(2025, 'Abu Dhabi')
    print(msg)
    
    if success:
        standings = tracker.get_live_standings()
        if standings is not None:
            print("\n🏁 Current Standings:")
            print(standings.head(5))
