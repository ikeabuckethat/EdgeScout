"""Separate metric implementation and leakage tests, no sports claims from fixtures."""
import json, math, pathlib, unittest
import numpy as np
import pandas as pd
from pipeline import ROOT, audit_schedule, features, fit, FEATURES, audit_team

class Checks(unittest.TestCase):
    def setUp(self):
        self.games,_=audit_schedule(pd.read_csv(ROOT/'data/schedule_excerpt.csv'))
    def test_current_and_future_outcomes_cannot_change_pregame_features(self):
        a=features(self.games); changed=self.games.copy(); date=pd.Timestamp('1999-09-19')
        changed.loc[changed.gameday>=date,'home_score']+=100
        b=features(changed)
        pd.testing.assert_frame_equal(a[FEATURES+['elo_prob']],b[FEATURES+['elo_prob']])
    def test_same_day_row_order_invariance(self):
        a=features(self.games).sort_values('game_id').reset_index(drop=True)
        b=features(self.games.sample(frac=1,random_state=42)).sort_values('game_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b)
    def test_duplicate_game_rejected(self):
        with self.assertRaises(ValueError): audit_schedule(pd.concat([self.games,self.games.iloc[:1]],ignore_index=True))
    def test_missing_score_rejected(self):
        x=self.games.copy(); x.loc[0,'home_score']=np.nan
        with self.assertRaises(ValueError): audit_schedule(x)
    def test_epa_features_and_full_fit_on_unit_fixture(self):
        # Mathematical fixture solely to exercise the join/lag/fit code; not a dataset of actual EPA.
        rows=[]
        for r in self.games.itertuples():
            for t,o in [(r.home_team,r.away_team),(r.away_team,r.home_team)]:
                rows.append(dict(game_id=r.game_id,team=t,opponent_team=o,season=r.season,week=r.week,season_type='REG',passing_epa=1.,rushing_epa=2.,attempts=20,carries=10,sacks_suffered=2))
        raw=pd.DataFrame(rows); team,_=audit_team(raw,self.games)
        a=features(self.games,team); x=team.copy(); ids=set(self.games.loc[self.games.week==2,'game_id']); x.loc[x.game_id.isin(ids),'epa']+=1000
        b=features(self.games,x)
        pd.testing.assert_frame_equal(a[FEATURES],b[FEATURES])
        model=fit(a[a.week==1],FEATURES); p=model.predict_proba(a.loc[a.week==2,FEATURES])[:,1]
        self.assertTrue(((p>0)&(p<1)).all())
    def test_separate_metric_recomputation(self):
        d=pd.read_csv(ROOT/'results/smoke_predictions.csv'); report=json.loads((ROOT/'results/smoke_results.json').read_text())
        for name,m in report['metrics'].items():
            y=d.y.tolist(); p=d[name].tolist(); n=len(y)
            b=sum((v-q)**2 for v,q in zip(y,p))/n
            l=-sum(v*math.log(q)+(1-v)*math.log1p(-q) for v,q in zip(y,p))/n
            self.assertAlmostEqual(b,m['brier'],places=12); self.assertAlmostEqual(l,m['log_loss'],places=12)
if __name__=='__main__': unittest.main(verbosity=2)
