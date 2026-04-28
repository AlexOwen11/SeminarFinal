from fastapi import FastAPI
import pandas as pd

#Run With py -m uvicorn Main:app --reload

app = FastAPI()

# ---------------- LOAD DATA ----------------
data = pd.read_csv("Data_MLB_2024_StatcastPostseason_PitchByPitch_20241102a.csv")
stats = pd.read_csv("stats.csv")

# Format names
stats['Batter_Name'] = stats['last_name, first_name'].apply(lambda x: ' '.join(x.split(', ')[::-1]))
data['Pitcher_Name'] = data['player_name'].apply(lambda x: ' '.join(x.split(', ')[::-1]))

# Merge datasets
df = data.merge(stats, how="left", left_on="batter", right_on="player_id")
df = df.drop(columns=['player_id','year','last_name, first_name', 'player_name'])

# Outs list
outs_list = [
    'field_out', 'strikeout_double_play', 'sac_fly',
    'fielders_choice_out', 'double_play',
    'grounded_into_double_play', 'strikeout',
    'sac_bunt', 'force_out'
]

df['events'] = df['events'].astype(str).str.lower()
df['pitch_type'] = df['pitch_type'].astype(str).str.strip().str.upper()

# ---------------- ROUTES ----------------

# Root route
@app.get("/")
def home():
    return {
        "title": "MLB Postseason Data API",
        "options": {
            "1": {"description": "Search for Batter ID", "endpoint": "/batter/{name}"},
            "2": {"description": "Search for Pitcher ID", "endpoint": "/pitcher/{name}"},
            "3": {"description": "Number of pitches by pitcher", "endpoint": "/pitches/{name}"},
            "4": {"description": "Pitcher strikeout rate", "endpoint": "/strikeout_rate/{name}"},
            "5": {"description": "Most common outcome", "endpoint": "/most_common_event"},
            "6": {
                "description": "Pitch outcome breakdown",
                "endpoint": "/pitch_breakdown?pitch_type=FF&pitcher_name=NAME"
            }
        }
    }

# 1. Search Pitcher ID
@app.get("/pitcher/{name}")
def search_pitcher(name: str):
    name = name.title()
    match = df[df['Pitcher_Name'] == name]

    if match.empty:
        return {"error": "Pitcher not found"}

    player_id = match['pitcher'].values[0]
    return {"pitcher": name, "id": int(player_id)}

# 2. Search Batter ID
@app.get("/batter/{name}")
def search_batter(name: str):
    name = name.title()
    match = df[df['Batter_Name'] == name]

    if match.empty:
        return {"error": "Batter not found"}

    player_id = match['batter'].values[0]
    return {"batter": name, "id": int(player_id)}

# 3. Number of pitches by pitcher
@app.get("/pitches/{name}")
def get_pitches(name: str):
    name = name.title()
    result = df[df['Pitcher_Name'] == name]

    if result.empty:
        return {"error": "Pitcher not found"}

    return {
        "pitcher": name,
        "total_pitches": len(result)
    }

# 4. Strikeout rate
@app.get("/strikeout_rate/{name}")
def strikeout_rate(name: str):
    name = name.title()
    pitcher_df = df[df['Pitcher_Name'] == name]

    if pitcher_df.empty:
        return {"error": "Pitcher not found"}

    last_pitch_df = pitcher_df.groupby(
        ['game_date', 'inning', 'inning_topbot', 'batter', 'at_bat_number']
    ).tail(1)

    strikeouts = last_pitch_df[last_pitch_df['events'] == 'strikeout']
    rate = len(strikeouts) / len(last_pitch_df)

    return {
        "pitcher": name,
        "strikeout_rate": f"{rate:.2%}"
    }

# 5. Most common event
@app.get("/most_common_event")
def most_common_event():
    most_common = df['events'].value_counts()

    return {
        "event": most_common.idxmax(),
        "count": int(most_common.max())
    }

# 6. Pitch outcome breakdown
@app.get("/pitch_breakdown/{pitch_type}/{pitcher_name}")
def pitch_outcome_breakdown_path(pitch_type: str, pitcher_name: str):
    pitch_type = pitch_type.upper().strip()
    pitcher_name = pitcher_name.title().strip()

    temp_df = df.copy()

    # Normalize columns
    temp_df['pitch_type'] = temp_df['pitch_type'].astype(str).str.strip().str.upper()
    temp_df['events'] = temp_df['events'].astype(str).str.strip().str.lower()

    # Filter pitcher
    temp_df = temp_df[temp_df['Pitcher_Name'] == pitcher_name]
    if temp_df.empty:
        return {"error": "Pitcher not found"}

    # Last pitch of each at-bat
    last_pitch_df = temp_df.groupby(
        ['game_date', 'inning', 'inning_topbot', 'batter', 'at_bat_number']
    ).tail(1)

    if last_pitch_df.empty:
        return {"error": "No at-bat data found"}

    # Filter pitch type
    pitch_df = last_pitch_df[last_pitch_df['pitch_type'] == pitch_type]

    if pitch_df.empty:
        return {
            "error": "No data for that pitch type",
            "available_pitch_types": last_pitch_df['pitch_type'].dropna().unique().tolist()
        }

    # Outs
    outs_df = pitch_df[pitch_df['events'].str.contains('out|strikeout', case=False, na=False)]

    if outs_df.empty:
        return {
            "message": "No outs recorded for this pitch type",
            "total_samples": len(pitch_df)
        }

    counts = outs_df['events'].value_counts().to_dict()

    return {
        "pitch_type": pitch_type,
        "pitcher": pitcher_name,
        "total_outs": len(outs_df),
        "breakdown": counts
    }
# 7. At-bats descriptions
@app.get("/atbats/{batter}")
def at_bats(batter: str):
    batter = batter.title()
    match = df[df['Batter_Name'] == batter]

    if match.empty:
        return {"error": "Batter not found"}

    match = match.sort_values(by=['game_date', 'at_bat_number', 'pitch_number'])

    unique_abs = match.drop_duplicates(
        subset=['game_date', 'at_bat_number'],
        keep='last'
    )

    descriptions = unique_abs['des'].tolist()

    return {
        "batter": batter,
        "at_bats": len(descriptions),
        "descriptions": descriptions
    }

# 8. Pitcher vs Batter Matchup
@app.get("/matchup/{pitcher}/{batter}")
def matchup(pitcher: str, batter: str):
    pitcher = pitcher.title().strip()
    batter = batter.title().strip()

    temp = df[
        (df['Pitcher_Name'] == pitcher) &
        (df['Batter_Name'] == batter)
    ]

    if temp.empty:
        return {"error": "No matchup data found"}

    last_pitch = temp.groupby(
        ['game_date','inning','inning_topbot','batter','at_bat_number']
    ).tail(1)

    hits_list = ['single','double','triple','home_run']
    hits = last_pitch['events'].isin(hits_list).sum()
    abs_ = len(last_pitch)

    avg = hits / abs_ if abs_ > 0 else 0

    return {
        "pitcher": pitcher,
        "batter": batter,
        "at_bats": abs_,
        "hits": int(hits),
        "batting_avg": round(avg, 3),
        "outcomes": last_pitch['events'].value_counts().to_dict()
    }

# 9. Best pitch for Pitcher
@app.get("/best_pitch/{pitcher}")
def best_pitch(pitcher: str):
    pitcher = pitcher.title().strip()

    temp = df[df['Pitcher_Name'] == pitcher]

    if temp.empty:
        return {"error": "Pitcher not found"}

    temp['pitch_type'] = temp['pitch_type'].astype(str).str.strip().str.upper()
    temp['events'] = temp['events'].astype(str).str.lower()

    last_pitch = temp.groupby(
        ['game_date','inning','inning_topbot','batter','at_bat_number']
    ).tail(1)

    outs = last_pitch['events'].str.contains('out|strikeout', na=False)

    results = {}
    for pitch in last_pitch['pitch_type'].dropna().unique():
        pitch_df = last_pitch[last_pitch['pitch_type'] == pitch]
        if len(pitch_df) > 0:
            out_rate = pitch_df['events'].str.contains('out|strikeout', na=False).mean()
            results[pitch] = round(out_rate, 3)

    if not results:
        return {"error": "No pitch data found"}

    best = max(results, key=results.get)

    return {
        "pitcher": pitcher,
        "best_pitch": best,
        "out_rate": results[best],
        "all_pitch_rates": results
    }

# 10. Pitch Usage
@app.get("/pitch_usage/{pitcher}")
def pitch_usage(pitcher: str):
    pitcher = pitcher.title().strip()

    temp = df[df['Pitcher_Name'] == pitcher]

    if temp.empty:
        return {"error": "Pitcher not found"}

    temp['pitch_type'] = temp['pitch_type'].astype(str).str.strip().str.upper()

    counts = temp['pitch_type'].value_counts()
    total = counts.sum()

    usage = {pitch: round(count/total, 3) for pitch, count in counts.items()}

    return {
        "pitcher": pitcher,
        "total_pitches": int(total),
        "usage": usage
    }

# 11. Clutch Performance
@app.get("/clutch/{batter}")
def clutch_performance(batter: str):
    batter = batter.title().strip()

    temp = df[df['Batter_Name'] == batter]

    if temp.empty:
        return {"error": "Batter not found"}

    # 2-strike counts
    clutch_df = temp[temp['strikes'] == 2]

    if clutch_df.empty:
        return {"error": "No clutch situations found"}

    last_pitch = clutch_df.groupby(
        ['game_date','inning','inning_topbot','batter','at_bat_number']
    ).tail(1)

    hits_list = ['single','double','triple','home_run']
    hits = last_pitch['events'].isin(hits_list).sum()
    abs_ = len(last_pitch)

    avg = hits / abs_ if abs_ > 0 else 0

    return {
        "batter": batter,
        "clutch_at_bats": abs_,
        "clutch_hits": int(hits),
        "clutch_avg": round(avg, 3),
        "outcomes": last_pitch['events'].value_counts().to_dict()
    }

# 12. Game Summary

@app.get("/game_summary/{date}")
def game_summary(date: str):
    temp = df[df['game_date'] == date]

    if temp.empty:
        return {"error": "No data for that date"}

    last_pitch = temp.groupby(
        ['inning','inning_topbot','batter','at_bat_number']
    ).tail(1)

    hits_list = ['single','double','triple','home_run']
    hits = last_pitch['events'].isin(hits_list).sum()

    strikeouts = last_pitch['events'].str.contains('strikeout', na=False).sum()

    total_abs = len(last_pitch)

    return {
        "date": date,
        "total_at_bats": total_abs,
        "hits": int(hits),
        "strikeouts": int(strikeouts),
        "event_breakdown": last_pitch['events'].value_counts().to_dict()
    }





