"""Tests for the most consequential design risk: future-result leakage."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from project import load_data, make_features, FEATURES, boot_difference

class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,_=load_data()
        cls.features=make_features(cls.raw)

    def test_complete_chronological_data(self):
        self.assertEqual(len(self.raw),4180)
        self.assertTrue(self.raw.Date.is_monotonic_increasing)
        self.assertEqual(self.raw.groupby('season').size().tolist(),[380]*11)

    def test_future_results_do_not_change_earlier_features(self):
        cut=pd.Timestamp('2024-11-01')
        changed=self.raw.copy()
        mask=changed.Date.ge(cut)
        changed.loc[mask,['FTHG','FTAG','HST','AST']]=99
        changed.loc[mask,'FTR']='D'
        rebuilt=make_features(changed)
        columns=FEATURES['history_odds']
        pd.testing.assert_frame_equal(self.features.loc[~mask,columns],rebuilt.loc[~mask,columns])

    def test_same_date_results_do_not_change_same_date_features(self):
        date=self.raw.Date.iloc[500]
        changed=self.raw.copy()
        mask=changed.Date.eq(date)
        changed.loc[mask,['FTHG','FTAG','HST','AST']]=99
        changed.loc[mask,'FTR']='D'
        rebuilt=make_features(changed)
        cols=FEATURES['history_odds']
        pd.testing.assert_frame_equal(self.features.loc[mask,cols],rebuilt.loc[mask,cols])

    def test_feature_calculation_matches_manual_history(self):
        row=self.features.iloc[300]
        def prior(team):
            games=self.raw[(self.raw.Date<row.Date)&(self.raw.HomeTeam.eq(team)|self.raw.AwayTeam.eq(team))].tail(5)
            gf=np.where(games.HomeTeam.eq(team),games.FTHG,games.FTAG)
            return gf.mean()
        self.assertAlmostEqual(row.gf_diff,prior(row.HomeTeam)-prior(row.AwayTeam))
        probs=self.features[['prob_home','prob_draw','prob_away']].dropna()
        np.testing.assert_allclose(probs.sum(axis=1),1)

    def test_paired_bootstrap_identity(self):
        d=self.raw.tail(380)
        result=boot_difference(d.Y,d.Y,d.Y,d.Date,100)
        self.assertEqual(result,(0.,0.,0.))

if __name__=='__main__':unittest.main()
