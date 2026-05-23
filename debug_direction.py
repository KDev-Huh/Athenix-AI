import pandas as pd
import numpy as np
import sys, warnings
sys.path.insert(0, '.')
warnings.filterwarnings('ignore')

from socceraction.data.statsbomb import StatsBombLoader
import socceraction.spadl.statsbomb as sb_spadl

loader = StatsBombLoader(getter='local', root='data/StatsBombGithub/external/knn/data')
games = loader.games(43, 106)
game = games.iloc[0]
game_id = int(game['game_id'])
htid = int(game['home_team_id'])
print(f"game_id={game_id}, home_team_id={htid}")

# 원본 StatsBomb events (SPADL 변환 전)
events = loader.events(game_id)
shot_events = events[events['type_name'] == 'Shot'][['id','team_id','period','location','type_name']].copy()
shot_events['x'] = shot_events['location'].apply(lambda l: l[0] if isinstance(l, list) else None)
shot_events['y'] = shot_events['location'].apply(lambda l: l[1] if isinstance(l, list) else None)
print("\n=== 원본 StatsBomb 슛 좌표 (SPADL 변환 전) ===")
print(shot_events[['team_id','period','x','y']].to_string())
