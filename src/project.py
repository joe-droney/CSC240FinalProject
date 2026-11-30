"""Leakage-aware EPL analysis. Run from any directory: python src/project.py."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))
import json
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, precision_score, recall_score
import joblib

OUT = ROOT / 'outputs'
BASE = ['points_diff', 'sot_diff', 'rest_diff']
HISTORY = BASE + ['gf_diff', 'ga_diff']
FEATURES = {'no_goals': BASE, 'history': HISTORY, 'history_odds': HISTORY + ['prob_home', 'prob_draw', 'prob_away']}
SEED = 240

def load_data():
    frames, audit = [], []
    required = ['Date','HomeTeam','AwayTeam','FTHG','FTAG','FTR','HS','AS','HST','AST','B365H','B365D','B365A']
    for year in range(2014, 2025):
        tag = f'{year % 100:02d}{(year + 1) % 100:02d}'
        raw = pd.read_csv(ROOT / f'data/raw/E0_{tag}.csv')
        missing = set(required) - set(raw.columns)
        if missing:
            raise ValueError(f'{year}: missing columns {missing}')
        d = raw[required].copy()
        blank = d.isna().all(axis=1)
        d = d.loc[~blank].copy()
        d['Date'] = pd.to_datetime(d.Date, dayfirst=True, format='mixed', errors='raise')
        if d[['Date','HomeTeam','AwayTeam','FTHG','FTAG','FTR']].isna().any().any():
            raise ValueError('Missing identifiers/outcomes')
        for c in ['FTHG','FTAG','HS','AS','HST','AST','B365H','B365D','B365A']:
            d[c] = pd.to_numeric(d[c], errors='raise')
        assert len(d) == 380, (year, len(d))
        assert d.HomeTeam.nunique() == 20 and d.AwayTeam.nunique() == 20
        assert not d.duplicated(['HomeTeam','AwayTeam']).any()
        expected = np.where(d.FTHG > d.FTAG, 'H', np.where(d.FTHG == d.FTAG, 'D', 'A'))
        assert (expected == d.FTR).all()
        assert (d.FTHG.ge(0) & d.FTAG.ge(0)).all()
        assert d.Date.between(pd.Timestamp(year,7,1), pd.Timestamp(year+1,7,31)).all()
        assert not d.HomeTeam.eq(d.AwayTeam).any()
        for c in ['B365H','B365D','B365A']:
            d.loc[d[c].le(1), c] = np.nan
        d['season'] = year
        audit.append({'season':year,'matches':len(d),'source_columns':len(raw.columns),'blank_rows_removed':int(blank.sum()),'missing':d.isna().sum().to_dict()})
        frames.append(d)
    d = pd.concat(frames, ignore_index=True).sort_values(['Date','HomeTeam']).reset_index(drop=True)
    assert not d.duplicated(['Date','HomeTeam','AwayTeam']).any()
    d['Y'] = d.FTR.eq('H').astype(int)
    d['goal_margin'] = d.FTHG - d.FTAG
    return d, audit

def make_features(d):
    """Emit features for an entire date before incorporating ANY result on that date."""
    history = defaultdict(lambda: deque(maxlen=5))
    records = []
    for date, games in d.groupby('Date', sort=True):
        for idx, row in games.iterrows():
            values = {}
            for side, team in [('h',row.HomeTeam),('a',row.AwayTeam)]:
                past = history[team]
                for j, name in enumerate(['points','gf','ga','sot']):
                    vals = [p[j+1] for p in past]
                    values[f'{side}_{name}'] = np.nanmean(vals) if vals and not np.isnan(vals).all() else np.nan
                values[f'{side}_rest'] = (date-past[-1][0]).days if past else np.nan
                values[f'{side}_n_history'] = len(past)
            f = {name+'_diff': values['h_'+name] - values['a_'+name] for name in ['points','gf','ga','sot','rest']}
            odds = row[['B365H','B365D','B365A']].to_numpy(dtype=float)
            prob = (1/odds)/(1/odds).sum() if np.isfinite(odds).all() else [np.nan]*3
            f.update(dict(zip(['prob_home','prob_draw','prob_away'],prob)))
            f.update({'index':idx, 'home_history_count':values['h_n_history'], 'away_history_count':values['a_n_history']})
            records.append(f)
        for _, row in games.iterrows():
            hp = 3 if row.FTR=='H' else 1 if row.FTR=='D' else 0
            ap = 3 if row.FTR=='A' else 1 if row.FTR=='D' else 0
            history[row.HomeTeam].append((date,hp,row.FTHG,row.FTAG,row.HST))
            history[row.AwayTeam].append((date,ap,row.FTAG,row.FTHG,row.AST))
    return d.join(pd.DataFrame(records).set_index('index'))

def threshold_accuracy(estimator, X, y):
    return accuracy_score(y, estimator.predict_proba(X)[:, 1] >= .5)

def candidates(name):
    if name == 'logistic':
        estimator = LogisticRegression(max_iter=2000, random_state=SEED)
        grid = {'model__C':[0.01,0.1,1,10]}
    elif name == 'tree':
        estimator = DecisionTreeClassifier(random_state=SEED)
        grid = {'model__max_depth':[2,4,6], 'model__min_samples_leaf':[10,30]}
    else:
        estimator = RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1)
        grid = {'model__max_depth':[4,8,None], 'model__min_samples_leaf':[10,30]}
    return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler()),('model',estimator)]), list(ParameterGrid(grid))

def tune(d):
    """Four expanding folds: train 2014..v-1; validate season v, for v=2020..2023."""
    chosen, scores = {}, []
    for feature_set, cols in FEATURES.items():
        for name in ['logistic','tree','forest']:
            pipe, grid = candidates(name)
            best = None
            for params in grid:
                fold_scores = []
                for year in range(2020,2024):
                    tr, va = d[d.season < year], d[d.season == year]
                    fit = clone(pipe).set_params(**params).fit(tr[cols],tr.Y)
                    acc = accuracy_score(va.Y,fit.predict_proba(va[cols])[:,1] >= .5)
                    fold_scores.append(acc)
                    scores.append({'features':feature_set,'model':name,'params':json.dumps(params,sort_keys=True),'validation_season':year,'accuracy':acc,'train_n':len(tr),'validation_n':len(va)})
                score = float(np.mean(fold_scores))
                if best is None or score > best[0]:
                    best = (score,params)
            key = name+'__'+feature_set
            chosen[key] = {'model':name,'features':feature_set,'params':best[1],'validation_accuracy':best[0]}
            print(key, round(best[0],4), best[1], flush=True)
    pd.DataFrame(scores).to_csv(OUT/'validation_scores.csv',index=False)
    (OUT/'selected_configurations.json').write_text(json.dumps(chosen,indent=2))
    return chosen

def boot_difference(y, a, b, dates, repetitions=4000):
    # Paired cluster bootstrap: resample Monday-Sunday calendar weeks, not matches.
    weeks = pd.to_datetime(dates).dt.to_period('W-SUN').astype(str).to_numpy()
    delta = (np.asarray(a)==np.asarray(y)).astype(float)-(np.asarray(b)==np.asarray(y)).astype(float)
    groups = pd.DataFrame({'week':weeks,'delta':delta}).groupby('week').delta.agg(['sum','count'])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0,len(groups),size=(repetitions,len(groups)))
    values = groups['sum'].to_numpy()[draws].sum(axis=1)/groups['count'].to_numpy()[draws].sum(axis=1)
    return float(delta.mean()), *np.quantile(values,[.025,.975]).tolist()

def evaluate(d, chosen):
    tr, te = d[d.season < 2024], d[d.season == 2024]
    # Selection finishes, including feature sets, before accessing held-out outcomes.
    champion = max(chosen, key=lambda k:chosen[k]['validation_accuracy'])
    importance = []
    for key,cfg in chosen.items():
        cols=FEATURES[cfg['features']]
        pipe,_=candidates(cfg['model'])
        pre, val = d[d.season<2023],d[d.season==2023]
        fitted=pipe.set_params(**cfg['params']).fit(pre[cols],pre.Y)
        imp=permutation_importance(fitted,val[cols],val.Y,scoring=threshold_accuracy,n_repeats=20,random_state=SEED,n_jobs=1)
        for col,m,s in zip(cols,imp.importances_mean,imp.importances_std):
            importance.append({'configuration':key,'feature':col,'accuracy_decrease':m,'repeat_std':s})
    pd.DataFrame(importance).to_csv(OUT/'validation_importance.csv',index=False)
    preds=te[['Date','season','HomeTeam','AwayTeam','Y','FTHG','FTAG']].copy()
    majority=int(tr.Y.value_counts().idxmax())
    predictions={'majority':np.full(len(te),majority)}
    probabilities={'majority':np.full(len(te),tr.Y.mean())}
    coefficients=[]
    for key,cfg in chosen.items():
        cols=FEATURES[cfg['features']]
        pipe,_=candidates(cfg['model'])
        fit=pipe.set_params(**cfg['params']).fit(tr[cols],tr.Y)
        joblib.dump(fit,OUT/'models'/f'{key}.joblib')
        probabilities[key]=fit.predict_proba(te[cols])[:,1]
        predictions[key]=(probabilities[key]>=.5).astype(int)
        if cfg['model']=='logistic':
            names=fit[:-1].get_feature_names_out(cols)
            for n,v in zip(names,fit['model'].coef_[0]):
                coefficients.append({'configuration':key,'feature':n,'standardized_coefficient':v})
    # Independent market probability benchmark; missing odds get training prevalence.
    probabilities['odds_only']=te.prob_home.fillna(tr.Y.mean()).to_numpy()
    predictions['odds_only']=(probabilities['odds_only']>=.5).astype(int)
    metrics=[]
    for key,p in predictions.items():
        preds[key+'_prediction']=p
        preds[key+'_probability']=probabilities[key]
        diff,lo,hi=boot_difference(te.Y,p,predictions['majority'],te.Date)
        tn,fp,fn,tp=confusion_matrix(te.Y,p,labels=[0,1]).ravel()
        metrics.append({'configuration':key,'accuracy':accuracy_score(te.Y,p),'precision':precision_score(te.Y,p,zero_division=0),'recall':recall_score(te.Y,p,zero_division=0),'f1':f1_score(te.Y,p,zero_division=0),'roc_auc':roc_auc_score(te.Y,probabilities[key]),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'gain_vs_majority':diff,'gain_ci_low':lo,'gain_ci_high':hi})
    preds.to_csv(OUT/'test_predictions.csv',index=False)
    pd.DataFrame(coefficients).to_csv(OUT/'logistic_coefficients.csv',index=False)
    metrics=pd.DataFrame(metrics).sort_values('accuracy',ascending=False)
    metrics.to_csv(OUT/'test_metrics.csv',index=False)
    comparisons=[]
    pairs=[]
    for name in ['logistic','tree','forest']:
        pairs += [('H1',name+'__history',name+'__no_goals'),('H2',name+'__history_odds',name+'__history')]
    for other in ['logistic','tree']:
        pairs += [('H3','forest__history_odds',other+'__history_odds')]
    for hypothesis,a,b in pairs:
        diff,lo,hi=boot_difference(te.Y,predictions[a],predictions[b],te.Date)
        comparisons.append({'hypothesis':hypothesis,'a':a,'b':b,'accuracy_difference':diff,'ci_low':lo,'ci_high':hi})
    pd.DataFrame(comparisons).to_csv(OUT/'hypothesis_comparisons.csv',index=False)
    meta={'seed':SEED,'training_matches':len(tr),'test_matches':len(te),'validation_selected_configuration':champion,'best_test_configuration':metrics.iloc[0].configuration,'majority_class':majority,'bootstrap_repetitions':4000,'validation_years':[2020,2021,2022,2023]}
    (OUT/'run_summary.json').write_text(json.dumps(meta,indent=2))
    return metrics,pd.DataFrame(comparisons),preds,meta

def describe(d):
    rows=[]
    for year,g in d.groupby('season'):
        rows.append({'season':year,'label':f'{year}-{str(year+1)[-2:]}','matches':len(g),'home_wins':int(g.FTR.eq('H').sum()),'draws':int(g.FTR.eq('D').sum()),'away_wins':int(g.FTR.eq('A').sum()),'home_win_rate':g.Y.mean(),'mean_home_goal_margin':g.goal_margin.mean()})
    seasons=pd.DataFrame(rows)
    seasons.to_csv(OUT/'season_summary.csv',index=False)
    pandemic=d.season.isin([2019,2020])
    pd.DataFrame([{'group':label,'matches':int(mask.sum()),'home_win_rate':d.loc[mask,'Y'].mean(),'mean_home_goal_margin':d.loc[mask,'goal_margin'].mean()} for label,mask in [('pandemic_seasons',pandemic),('other_seasons',~pandemic)]]).to_csv(OUT/'pandemic_comparison.csv',index=False)
    return seasons

def figures(d,seasons,metrics,preds,meta):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    axes[0].plot(seasons.label,100*seasons.home_win_rate,marker='o',color='#176b89')
    axes[0].set_ylabel('Home wins (%)')
    axes[1].bar(seasons.label,seasons.mean_home_goal_margin,color=['#db9140' if y in [2019,2020] else '#176b89' for y in seasons.season])
    axes[1].axhline(0,color='black',lw=.6);axes[1].set_ylabel('Mean home goal margin');axes[1].tick_params(axis='x',rotation=45)
    fig.suptitle('EPL home outcomes by season (orange: pandemic-affected seasons)');fig.tight_layout();fig.savefig(OUT/'figures/season_patterns.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6));sort=metrics.sort_values('accuracy');ax.barh(sort.configuration,sort.accuracy,color='#176b89');ax.set_xlabel('2024-25 accuracy');ax.set_xlim(0,1);ax.set_title('Held-out performance: all prespecified configurations');fig.tight_layout();fig.savefig(OUT/'figures/model_accuracy.png',dpi=170);plt.close(fig)
    key=meta['validation_selected_configuration']; p=preds[key+'_prediction'];cm=confusion_matrix(preds.Y,p,labels=[0,1])
    fig,ax=plt.subplots(figsize=(5,4));ax.imshow(cm,cmap='Blues');
    for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center',color='white' if v>cm.max()/2 else 'black',fontsize=16)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Not home win','Home win'],yticklabels=['Not home win','Home win'],xlabel='Predicted',ylabel='Actual',title='Validation-selected model: '+key);fig.tight_layout();fig.savefig(OUT/'figures/confusion_matrix.png',dpi=170);plt.close(fig)
    imp=pd.read_csv(OUT/'validation_importance.csv');imp=imp[imp.configuration.eq(key)].sort_values('accuracy_decrease')
    fig,ax=plt.subplots(figsize=(8,4));ax.barh(imp.feature,imp.accuracy_decrease,xerr=imp.repeat_std,color='#176b89');ax.axvline(0,color='black',lw=.6);ax.set_xlabel('Validation accuracy decrease (error bars: shuffle SD)');ax.set_title('Exploratory importance on 2023-24 validation season');fig.tight_layout();fig.savefig(OUT/'figures/feature_importance.png',dpi=170);plt.close(fig)

def main():
    for p in [OUT,OUT/'figures',OUT/'models',ROOT/'data/processed']:p.mkdir(parents=True,exist_ok=True)
    d,audit=load_data()
    (OUT/'data_audit.json').write_text(json.dumps(audit,indent=2))
    d.to_csv(ROOT/'data/processed/clean_matches.csv',index=False)
    d=make_features(d)
    d.to_csv(ROOT/'data/processed/match_features.csv',index=False)
    seasons=describe(d)
    chosen=tune(d)
    metrics,comparisons,preds,meta=evaluate(d,chosen)
    figures(d,seasons,metrics,preds,meta)
    print(metrics[['configuration','accuracy','f1','roc_auc']].to_string(index=False))

if __name__=='__main__':main()
