import traceback
from flask import Flask, render_template, request
import joblib
import pandas as pd
import os
import numpy as np
import plotly.io
import plotly
import json
import plotly.express as px
import plotly.graph_objects as go  
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

app = Flask(__name__)
categorical_features = ['batting_team', 'bowling_team', 'city']
numerical_features = ['runs_left', 'balls_left', 'wickets_remaining', 'total_run_x', 'crr', 'rrr']
def load_model():
    model_path = 'models/ra_pipe.pkl'
    features_path = 'models/feature_names.pkl'
    trf_path = 'models/trf.pkl'
    
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        if os.path.exists(trf_path):
            trf = joblib.load(trf_path)
            feature_names = joblib.load(features_path) if os.path.exists(features_path) else None
            print(f"✅ BENCHMARK MODEL + TRF LOADED: {model_path}")
        else:
            trf = ColumnTransformer([
                ('trf', OneHotEncoder(sparse_output=False, drop='first'), categorical_features)
            ], remainder='passthrough')
            feature_names = trf.get_feature_names_out()
            joblib.dump(feature_names, features_path)
            print("⚠️ Transformer recreated + feature_names saved")
        return model, feature_names, trf, True
    try:
        model = joblib.load('ra_pipe.pkl')
        trf = ColumnTransformer([
            ('trf', OneHotEncoder(sparse_output=False, drop='first'), categorical_features)
        ], remainder='passthrough')
        feature_names = None
        print("⚠️ ORIGINAL MODEL (run benchmark to upgrade)")
        return model, feature_names, trf, False
    except:
        print("❌ NO MODEL - Run python model_benchmark.py")
        return None, None, None, False
model, feature_names, trf, is_benchmark = load_model()
print(f"🚀 Global load complete: model={model is not None}, benchmark={is_benchmark}")
@app.after_request
def no_cache(response):
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/')
@app.route('/home')
def home():
    status = "✅ BENCHMARK READY" if model and is_benchmark else "⚠️ UPGRADE NEEDED"
    return render_template('index.html', benchmark=status)

@app.route('/predict')
def predict():
    return render_template('predict.html')

@app.route('/models')
def models():
    try:
        base_path = os.path.dirname(os.path.abspath(__file__)) 
        metrics = pd.read_csv(os.path.join(base_path, 'model_metrics.csv'))  
        
        return render_template('model.html', 
                             metrics=metrics.to_dict('records'),
                             table=metrics.to_html(classes='table table-striped'))
    except:
        return render_template('model.html', error="Run model_benchmark.py first!")

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/result')
def result():
    return render_template('result.html')
@app.route('/dashboard')
def dashboard():
    error = None
    try:
        base_path = os.path.dirname(os.path.abspath(__file__))
        df = pd.read_csv(os.path.join(base_path, 'dataset.csv'))
        matches_df = pd.read_csv(os.path.join(base_path, 'static/matches.csv'))
    except FileNotFoundError as e:
        return render_template('dashboard.html', error=f"Missing file: {str(e)}")
    except Exception as e:
        return render_template('dashboard.html', error=f"Data loading error: {str(e)}")
    df['overs_left'] = pd.to_numeric(df['balls_left'], errors='coerce') / 6  # Convert + divide

  # PERFECT MATCH: GT biggest bar/bubble, DC smallest
    team_stats = df.groupby('batting_team')['results'].agg(['mean', 'count']).reset_index()
    team_stats['win_pct'] = (team_stats['mean'] * 100).round(1)
    team_stats = team_stats.nlargest(10, 'win_pct')

    fig1 = px.bar(team_stats, x='batting_team', y='win_pct',
                title="🏏 Successfully Chased", height=450,
                color='count', color_continuous_scale='Viridis',
                hover_data=['count'],  # REQUIRED for %{hoverdata.count}
                text='win_pct')  # REQUIRED for %{text:.1f}%
    
    fig1.update_traces(customdata=team_stats['count'])

    fig1.update_traces(
        texttemplate='%{text:.1f}%<extra></extra>',  # 80.5% ON BARS
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>Win: %{y:.1f}%<br>Matches: %{customdata}<extra></extra>'
        # NO customdata needed with hover_data
    )

    fig1.update_layout(
        font_family="Roboto", title_font_size=16, showlegend=False,
        xaxis_tickangle=-45, yaxis_title="Win %",
        height=450, plot_bgcolor='rgba(248,250,252,0.95)'
    )

    # Chart 2: Venue Average Scores
    venue_stats = (df.groupby('city')['total_run_x'].agg(['mean', 'count']).round(1)
                  .sort_values('mean', ascending=False).head(15)
                  .reset_index().rename(columns={'mean': 'avg_score', 'count': 'matches'}))
    fig2 = px.bar(venue_stats, x='city', y='avg_score', title='Average Scores By Venue',
                 hover_data=['matches'], color='avg_score', color_continuous_scale='Viridis',
                 text='avg_score', height=380)
    fig2.update_layout(font_family="Roboto", font_size=12, title_font_size=16, showlegend=False, 
                      xaxis_tickangle=45, margin={"t": 40, "b": 60, "l": 40, "r": 40},paper_bgcolor='rgba(255,255,255,0.95)',plot_bgcolor='rgba(248,250,252,0.95)')
    fig2.update_traces(textfont_size=12, marker_line_color='rgb(8,48,107)', marker_line_width=1.5)
    fig2.update_xaxes(title="Venue", gridcolor='rgba(255,255,255,0.2)')
    fig2.update_yaxes(title="Average Score", gridcolor='rgba(255,255,255,0.2)')
    
    # Chart 3: Team Win Rates
    win_rates = []
    for team in matches_df['team1'].value_counts().index:
        team_wins = ((matches_df['team1'] == team) & (matches_df['winner'] == team)).sum() + \
                    ((matches_df['team2'] == team) & (matches_df['winner'] == team)).sum()
        total_matches = (matches_df['team1'] == team).sum() + (matches_df['team2'] == team).sum()
        win_pct = (team_wins / total_matches * 100) if total_matches > 0 else 0
        win_rates.append({'team': team, 'win_rate': win_pct, 'matches': total_matches})
    win_df = pd.DataFrame(win_rates).sort_values('win_rate', ascending=False).head(12)
    fig3 = px.bar(win_df, x='team', y='win_rate', title='Top 12 Team Win Rate',
                 hover_data=['matches'], color='win_rate', color_continuous_scale='Reds',
                 text='win_rate', height=380)
    fig3.update_layout(font_family="Roboto", font_size=12, title_font_size=16, showlegend=False, 
                      xaxis_tickangle=-45, yaxis=dict(range=[0, 100]), margin={"t": 40, "b": 60, "l": 40, "r": 40},paper_bgcolor='rgba(255,255,255,0.95)',plot_bgcolor='rgba(248,250,252,0.95)')
    fig3.update_traces(textfont_size=12, texttemplate='%{text:.1f}%', marker_line_color='darkred', marker_line_width=2)
    fig3.update_xaxes(title="Team", gridcolor='rgba(255,255,255,0.2)')
    fig3.update_yaxes(title="Win %", gridcolor='rgba(255,255,255,0.2)')
    
    # Chart 4: Pressure Situations Heatmap
    # High pressure: ≤4 wkts + high RRR
   # Chart 4: FIXED Clutch Win %
    df['rrr'] = np.where((df['balls_left'] > 0) & df['balls_left'].notna(), df['runs_left'] / (df['balls_left']/6), np.nan) 
    df_clutch = df[(df['wickets_remaining'] <= 8) & (df['rrr'] > 10)].copy()
    team_clutch = df_clutch.groupby(['batting_team', 'results']).size().unstack(fill_value=0)
    clutch_pct = (team_clutch.div(team_clutch.sum(axis=1), axis=0) * 100).round(1)
    clutch_pct.columns = ['loss_pct', 'win_pct']  # Only 2 columns
    clutch_pct = clutch_pct.reset_index()
    fig4 = px.bar(clutch_pct, x='batting_team', y='win_pct', title='Clutch Performance', height=380,text_auto=True, color='win_pct', color_continuous_scale='Greens')

    fig4.update_layout(font_family="Roboto", font_size=12, title_font_size=16, showlegend=False,xaxis_tickangle=-45, yaxis_title="Win %", margin={"t": 40, "b": 60, "l": 40, "r": 40},paper_bgcolor='rgba(255,255,255,0.95)', plot_bgcolor='rgba(248,250,252,0.95)')
    # DEBUG PRINTS - ADD THESE 4 LINES
    print("🐛 CHART1:", dict(x=fig1.data[0].x[:3], y=fig1.data[0].y[:3]))
    print("🐛 CHART2:", dict(x=fig2.data[0].x[:3], y=fig2.data[0].y[:3])) 
    print("🐛 CHART3:", dict(x=fig3.data[0].x[:3], y=fig3.data[0].y[:3]))
    print("🐛 CHART4:", dict(x=fig4.data[0].x[:3], y=fig4.data[0].y[:3]))

    print(f"🔥 DASHBOARD: fig1={len(fig1.data)}traces, fig4={len(clutch_pct)}teams")
    print("📦 SENDING FIGS:", type(fig1), "GT:", team_stats['win_pct'].iloc[0])
    return render_template('dashboard.html',
        chart1_json=json.dumps(fig1.to_plotly_json(), cls=plotly.utils.PlotlyJSONEncoder),
        chart2_json=json.dumps(fig2.to_plotly_json(), cls=plotly.utils.PlotlyJSONEncoder),
        chart3_json=json.dumps(fig3.to_plotly_json(), cls=plotly.utils.PlotlyJSONEncoder),
        chart4_json=json.dumps(fig4.to_plotly_json(), cls=plotly.utils.PlotlyJSONEncoder),
        error=None)


@app.route('/explain')
def explain():
    if model is None:
        return render_template('explain.html', features=[{'name': 'No model loaded', 'importance': 'N/A'}])
    
    try:
        if hasattr(model, 'named_steps') and 'step2' in model.named_steps:
            step2 = model.named_steps['step2']
            step1 = model.named_steps['step1']
        elif hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            if feature_names is not None:
                feature_names_full = feature_names
            else:
                feature_names_full = categorical_features + numerical_features
            step1 = trf
        else:
            return render_template('explain.html', features=[{'name': 'Feature importances not available', 'importance': 'N/A'}])
        feature_names_out = step1.get_feature_names_out()
        importances = step2.feature_importances_
        
        feature_mapping = {
            'remainder__rrr': 'Required Run Rate (RRR)',
            'remainder__runs_left': 'Runs Remaining',
            'remainder__balls_left': 'Balls Remaining',
            'remainder__total_run_x': 'Runs Scored',
            'remainder__crr': 'Current Run Rate (CRR)',
            'remainder__wickets_remaining': 'Wickets Remaining'
        }
        idx = np.argsort(importances)[-5:][::-1]
        top_features = []
        
        for i in range(min(5, len(idx))):
            raw_name = str(feature_names_out[idx[i]])
            display_name = (feature_mapping.get(raw_name, raw_name)
                          .replace('remainder__', '')
                          .replace('__', ' / '))
            top_features.append({
                'name': display_name,
                'importance': f"{importances[idx[i]]:.1%}"
            })
    except Exception as e:
        top_features = [{'name': f'Error: {str(e)[:50]}', 'importance': 'N/A'}]
    
    return render_template('explain.html', features=top_features)

@app.route('/calculate', methods=['POST'])
def calculate():
    if model is None:
        return render_template('result.html', error="Model not found! Run model_benchmark.py")
    
    try:
        batting_team = request.form['batting_team']
        bowling_team = request.form['bowling_team']
        selected_city = request.form['selected_city']
        target = int(request.form['target'])
        score = int(request.form['score'])
        balls_left = int(request.form['balls_left'])
        wickets = int(request.form['wickets'])
        if balls_left <= 0:
            return render_template('result.html', error="Match is over!")
        if target <= score:
            return render_template('result.html', error="Target already achieved!")

        runs_left = target - score
        wickets_remaining = 10 - wickets
        overs_completed = max((120 - balls_left) / 6, 0.1)  # Safe division
        crr = score / overs_completed
        rrr = runs_left / (balls_left / 6)

        bowling_score = target
        batting_score = round(crr * (balls_left / 6)) + score

        input_data = pd.DataFrame({
            'batting_team': [batting_team], 'bowling_team': [bowling_team], 'city': [selected_city],
            'runs_left': [runs_left], 'balls_left': [balls_left], 'wickets_remaining': [wickets_remaining],
            'total_run_x': [target], 'crr': [crr], 'rrr': [rrr]
        })
        try:
            if is_benchmark and hasattr(model, 'predict_proba'):
                result = model.predict_proba(input_data)[0]
            else:
                input_encoded = trf.transform(input_data)
                result = model.predict_proba(input_encoded)[0]
            ml_win_prob = result[1] * 100
        except Exception as pred_error:
            return render_template('result.html', error=f"Prediction failed: {str(pred_error)}")
        score_diff = batting_score - target
        if score_diff < -10:
            win_probability = 0.3 * ml_win_prob + 0.7 * 20.0
        elif score_diff > 10:
            win_probability = 0.3 * ml_win_prob + 0.7 * 75.0
        elif score_diff < 0:
            win_probability = 0.6 * ml_win_prob + 0.4 * 35.0
        else:
            win_probability = 0.6 * ml_win_prob + 0.4 * 65.0

        win_probability = max(0, min(100, round(win_probability)))
        loss_probability = 100 - win_probability

        return render_template('result.html',
                              batting_team=batting_team, bowling_team=bowling_team,
                              win_probability=win_probability, loss_probability=loss_probability,
                              batting_score=batting_score, bowling_score=bowling_score,
                              current_score=score, ml_raw=f"{ml_win_prob:.1f}%",
                              model_status="BENCHMARK" if is_benchmark else "ORIGINAL")
    
    except Exception as e:
        return render_template('result.html', error=f"Input error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
