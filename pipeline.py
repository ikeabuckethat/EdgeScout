"""EdgeScout historical sports forecasting only. No market or account access."""
import argparse, collections, hashlib, json, pathlib, sys, urllib.request, datetime
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss, log_loss
import joblib
ROOT=pathlib.Path(__file__).resolve().parent
SCHEDULE='https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv'
TEAM='https://github.com/nflverse/nflverse-data/releases/download/stats_team/stats_team_week_{year}.csv.gz'
YEARS=range(2010,2026)
SCOLS='game_id season game_type week gameday away_team away_score home_team home_score location away_rest home_rest'.split()
TCOLS='game_id team opponent_team season week season_type passing_epa rushing_epa attempts carries sacks_suffered'.split()
FEATURES=['elo_diff','home_field','rest_diff','off_epa_diff','def_epa_advantage']
ALIASES={'OAK':'LV','SD':'LAC','STL':'LA','LAR':'LA','WSH':'WAS'}

def dump(obj,path):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+'\n')

def fetch(url,path):
    if path.exists(): return
    temp=path.with_suffix(path.suffix+'.partial')
    try:
        with urllib.request.urlopen(url,timeout=90) as response, temp.open('wb') as out:
            import shutil
            shutil.copyfileobj(response,out)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

def manifest(paths):
    return [{'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size,
             'source':SCHEDULE if p.name=='games.csv' else TEAM.format(year=p.name.split('_')[-1].split('.')[0])} for p in paths]

def schema(df,cols,label):
    absent=set(cols)-set(df.columns)
    if absent: raise ValueError(f'{label}: missing columns {sorted(absent)}')
    return df[cols].copy()

def audit_schedule(raw,years=None):
    d=schema(raw,SCOLS,'schedule')
    if years is not None: d=d[d.season.isin(years)&d.game_type.eq('REG')].copy()
    report={'rows':len(d),'missing':{k:int(v) for k,v in d.isna().sum().items()},'duplicate_rows':int(d.duplicated().sum()),'duplicate_game_ids':int(d.game_id.duplicated().sum()),'season_counts':{str(k):int(v) for k,v in d.groupby('season').size().items()},'ties':int((d.home_score==d.away_score).sum())}
    if years is not None:
        expected={str(y):256 if y<2021 else (271 if y==2022 else 272) for y in years}
        # nflverse may retain the canceled 2022 BUF-CIN game with missing scores.
        cancelled=d[(d.season==2022)&d.home_score.isna()&d.away_score.isna() & d.game_id.eq('2022_17_BUF_CIN')]
        report['known_cancelled_game_rows']=len(cancelled)
        d=d.drop(cancelled.index)
        report['expected_completed_games']=expected
        report['completed_season_counts']={str(k):int(v) for k,v in d.dropna(subset=['home_score','away_score']).groupby('season').size().items()}
        if report['completed_season_counts']!=expected: raise ValueError(f'Unexpected season counts: {report}')
    if d.empty or d.isna().any().any() or d.game_id.duplicated().any(): raise ValueError(f'Schedule failed completeness check: {report}')
    d['gameday']=pd.to_datetime(d.gameday,errors='raise')
    if not d.location.isin(['Home','Neutral']).all(): raise ValueError('Unexpected location')
    if not ((d[['home_score','away_score','home_rest','away_rest']]>=0).all().all()): raise ValueError('Negative score/rest')
    if (d.home_team==d.away_team).any(): raise ValueError('Same team both sides')
    d=d.sort_values(['gameday','game_id']).reset_index(drop=True)
    return d,report

def audit_team(raw,games):
    d=schema(raw,TCOLS,'team stats')
    expected=set(games.game_id)
    extra=d[~d.game_id.isin(expected)]
    d=d[d.game_id.isin(expected)].copy()
    report={'rows_matched':len(d),'rows_outside_cohort':len(extra),'missing':{k:int(v) for k,v in d.isna().sum().items()},'duplicate_game_team':int(d.duplicated(['game_id','team']).sum()),'missing_game_ids':sorted(expected-set(d.game_id))}
    if d.isna().any().any() or report['duplicate_game_team'] or report['missing_game_ids']: raise ValueError(f'Team data failed: {report}')
    if not d.groupby('game_id').size().eq(2).all(): raise ValueError('Expected exactly two team rows per game')
    schedule=games.set_index('game_id')
    for r in d.itertuples():
        g=schedule.loc[r.game_id]
        if {r.team,r.opponent_team}!={g.home_team,g.away_team} or r.team==r.opponent_team or r.season!=g.season or r.week!=g.week or r.season_type!='REG': raise ValueError(f'Inconsistent team metadata {r.game_id}')
    d['plays']=d.attempts+d.carries+d.sacks_suffered
    d['epa']=d.passing_epa+d.rushing_epa
    if (d.plays<=0).any() or not np.isfinite(d[['plays','epa']]).all().all(): raise ValueError('Invalid EPA/attempts')
    return d,report

def features(games,team=None):
    ratings=collections.defaultdict(lambda:1500.0)
    history=collections.defaultdict(lambda:collections.deque(maxlen=8))
    stats={} if team is None else {(r.game_id,r.team):(r.epa,r.plays) for r in team.itertuples()}
    rows=[]; last_season=None
    def hist(t):
        h=history[t]
        if not h: return 0.0,0.0,0
        a=np.array(h); return a[:,0].sum()/a[:,1].sum(),a[:,2].sum()/a[:,3].sum(),len(h)
    # All forecasts for a date use state as of previous date. No same-day result leakage.
    for day,group in games.groupby('gameday',sort=True):
        season=int(group.season.iloc[0]); assert group.season.nunique()==1
        if season!=last_season:
            for t in list(ratings): ratings[t]=1500+0.67*(ratings[t]-1500)
            last_season=season
        updates=[]; seen=set()
        for r in group.itertuples():
            h=ALIASES.get(r.home_team,r.home_team); a=ALIASES.get(r.away_team,r.away_team)
            if h in seen or a in seen: raise ValueError('Team scheduled twice on one date')
            seen.update([h,a]); diff=ratings[h]-ratings[a]; hf=int(r.location=='Home')
            p=1/(1+10**(-(diff+55*hf)/400)); y=int(r.home_score>r.away_score)
            ho,hd,hn=hist(h); ao,ad,an=hist(a)
            rows.append(dict(game_id=r.game_id,season=season,week=r.week,gameday=day,home_team=r.home_team,away_team=r.away_team,y=y,tie=int(r.home_score==r.away_score),elo_prob=p,elo_diff=diff,home_field=hf,rest_diff=float(r.home_rest-r.away_rest),off_epa_diff=ho-ao,def_epa_advantage=ad-hd,home_history_games=hn,away_history_games=an))
            score=.5 if r.home_score==r.away_score else y
            updates.append((r,h,a,20*(score-p)))
        for r,h,a,delta in updates:
            ratings[h]+=delta; ratings[a]-=delta
            if team is not None:
                he,hp=stats[r.game_id,r.home_team]; ae,ap=stats[r.game_id,r.away_team]
                history[h].append((he,hp,ae,ap)); history[a].append((ae,ap,he,hp))
    return pd.DataFrame(rows)

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    return {'n':len(y),'brier':float(brier_score_loss(y,p)),'log_loss':float(log_loss(y,np.clip(p,1e-15,1-1e-15),labels=[0,1])),'mean_probability':float(p.mean()),'observed_home_win_rate':float(y.mean())}

def calibration(d,cols):
    rows=[]
    for model in cols:
        bins=pd.cut(d[model],np.linspace(0,1,11),include_lowest=True)
        for b,g in d.groupby(bins,observed=True):
            rows.append({'model':model,'bin':str(b),'n':len(g),'mean_probability':g[model].mean(),'observed_rate':g.y.mean()})
    return pd.DataFrame(rows)

def fit(train,cols):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=2000,random_state=42))
    model.fit(train[cols],train.y)
    return model

def compare(d,cols):
    return {c:metrics(d.y,d[c]) for c in cols}

def run_smoke(out):
    raw=pd.read_csv(ROOT/'data/schedule_excerpt.csv'); games,audit=audit_schedule(raw)
    d=features(games); train=d[d.week==1]; test=d[d.week==2].copy()
    # Explicitly a schedule-only reduced model; no EPA values are inferred.
    cols=['elo_diff','home_field','rest_diff']; model=fit(train,cols)
    test['schedule_only_logistic_prob']=model.predict_proba(test[cols])[:,1]
    test['base_rate']=train.y.mean()
    names=['elo_prob','schedule_only_logistic_prob','base_rate']
    d.drop(columns=['off_epa_diff','def_epa_advantage','home_history_games','away_history_games']).to_csv(out/'smoke_features.csv',index=False)
    test[['game_id','y']+names].to_csv(out/'smoke_predictions.csv',index=False)
    calibration(test,names).to_csv(out/'smoke_calibration.csv',index=False)
    result={'scope':'Partial real-data smoke test only; 1999 first 23 schedule rows; EPA unavailable; not ES-NFL-001 validation','audit':audit,'train_n':len(train),'test_n':len(test),'metrics':compare(test,names)}
    dump(result,out/'smoke_results.json'); print(json.dumps(result,indent=2))

def full(data,out,download):
    paths=[data/'games.csv']+[data/f'stats_team_week_{y}.csv.gz' for y in YEARS]
    if download:
        fetch(SCHEDULE,paths[0])
        for y,p in zip(YEARS,paths[1:]): fetch(TEAM.format(year=y),p)
    if not all(p.exists() for p in paths): raise FileNotFoundError('Missing raw files: '+', '.join(str(p) for p in paths if not p.exists()))
    dump({'retrieved_or_reused_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':manifest(paths)},out/'source_manifest.json')
    raw=pd.read_csv(paths[0],low_memory=False)
    dump({'raw_rows':len(raw),'raw_missing':{k:int(v) for k,v in raw.isna().sum().items()},'raw_duplicate_game_ids':int(raw.game_id.duplicated().sum())},out/'raw_schedule_audit.json')
    games,sa=audit_schedule(raw,YEARS)
    raw_team=pd.concat([pd.read_csv(p,low_memory=False) for p in paths[1:]],ignore_index=True)
    dump({'raw_rows':len(raw_team),'raw_missing':{k:int(v) for k,v in raw_team.isna().sum().items()}},out/'raw_team_audit.json')
        # Harmonize historical franchise abbreviations
    raw_team = raw_team.copy()
    for col in ("team", "opponent_team"):
        raw_team.loc[
            (raw_team[col].isin(["LA", "LAR"])) &
            (raw_team["season"] <= 2015), col
        ] = "STL"

        raw_team.loc[
            (raw_team[col] == "LAC") &
            (raw_team["season"] <= 2016), col
        ] = "SD"

        raw_team.loc[
            (raw_team[col] == "LV") &
            (raw_team["season"] <= 2019), col
        ] = "OAK"
    teams,ta=audit_team(raw_team,games); dump({'schedule':sa,'team':ta},out/'audit.json')
    d=features(games,teams); d.to_csv(out/'features.csv',index=False)
    train=d[d.season.between(2013,2019)]; val=d[d.season.between(2020,2022)]; test=d[d.season.between(2023,2025)].copy()
    # Hyperparameters frozen before seeing data. Validation is diagnostic only.
    model=fit(train,FEATURES); names=['elo_prob','logistic_prob','base_rate']
    result={'scope':'Historical regular season, binary home win (ties are not home wins)','feature_names':FEATURES,'train_n':len(train),'warmup_n':int((d.season<2013).sum()),'splits':{}}
    for label,split in [('validation',val.copy()),('holdout',test)]:
        split['logistic_prob']=model.predict_proba(split[FEATURES])[:,1]; split['base_rate']=train.y.mean()
        split.to_csv(out/f'{label}_predictions.csv',index=False)
        calibration(split,names).to_csv(out/f'{label}_calibration.csv',index=False)
        result['splits'][label]=compare(split,names)
    joblib.dump(model,out/'ES-NFL-001.joblib'); dump(result,out/'historical_results.json'); print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--download',action='store_true'); p.add_argument('--data',type=pathlib.Path,default=ROOT/'data'); p.add_argument('--out',type=pathlib.Path,default=ROOT/'results'); a=p.parse_args(); a.data.mkdir(parents=True,exist_ok=True); a.out.mkdir(parents=True,exist_ok=True)
    if a.smoke: run_smoke(a.out)
    else: full(a.data,a.out,a.download)
if __name__=='__main__': main()
