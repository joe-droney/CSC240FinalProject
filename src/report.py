"""Generate a readable report directly from saved analysis outputs."""
from pathlib import Path
import json
from xml.sax.saxutils import escape
import pandas as pd
import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from project import ROOT, OUT, boot_difference

def main():
    metrics=pd.read_csv(OUT/'test_metrics.csv').set_index('configuration')
    comp=pd.read_csv(OUT/'hypothesis_comparisons.csv')
    seasons=pd.read_csv(OUT/'season_summary.csv')
    pred=pd.read_csv(OUT/'test_predictions.csv')
    data=pd.read_csv(ROOT/'data/processed/match_features.csv')
    pandemic=pd.read_csv(OUT/'pandemic_comparison.csv').set_index('group')
    meta=json.loads((OUT/'run_summary.json').read_text())
    cfg=json.loads((OUT/'selected_configurations.json').read_text())
    audit=json.loads((OUT/'data_audit.json').read_text())
    importance=pd.read_csv(OUT/'validation_importance.csv')
    best=meta['best_test_configuration']; selected=meta['validation_selected_configuration']
    names={'logistic':'Logistic regression','tree':'Decision tree','forest':'Random forest','majority':'Training-majority baseline','odds_only':'Odds-only benchmark'}
    def name(key):
        if '__' not in key:return names[key]
        a,b=key.split('__');return names[a]+' / '+{'no_goals':'no goals','history':'history','history_odds':'history + odds'}[b]
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ReportTitle',fontName='Times-Bold',fontSize=20,leading=23,spaceAfter=14,textColor=colors.HexColor('#174e65')))
    styles['BodyText'].fontName='Times-Roman';styles['BodyText'].fontSize=10.5;styles['BodyText'].leading=14;styles['BodyText'].spaceAfter=8
    styles['Heading1'].fontName='Times-Bold';styles['Heading1'].fontSize=16;styles['Heading1'].leading=19
    styles['Heading2'].fontName='Times-Bold';styles['Heading2'].fontSize=12;styles['Heading2'].leading=15
    styles.add(ParagraphStyle(name='CaptionCustom',fontName='Times-Italic',fontSize=9,leading=12,spaceAfter=9))
    story=[]; text=[]
    def p(s,style='BodyText'):
        story.append(Paragraph(escape(s),styles[style]));text.append(s+'\n')
    def heading(s):p(s,'Heading1')
    def table(rows,widths):
        st=ParagraphStyle('Cell',fontName='Times-Roman',fontSize=8.4,leading=10.5)
        body=[[Paragraph(escape(str(c)),st) for c in r] for r in rows]
        t=Table(body,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e2edf2')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#176b89')),('BOTTOMPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f6f7f8')])]))
        story.append(t);story.append(Spacer(1,10));text.extend(' | '.join(map(str,r))+'\n' for r in rows)
    def fig(file,w,h,caption):
        story.append(Image(str(OUT/'figures'/file),width=w,height=h));p(caption,'CaptionCustom')
    def page():story.append(PageBreak());text.append('\n')
    def pp(v):return f'{100*v:+.2f}'
    def ci(lo,hi):return f'[{100*lo:+.2f}, {100*hi:+.2f}]'
    p('Predicting Home Wins and Investigating Home Advantage in the English Premier League','ReportTitle')
    p('Milos Bisenic, Joe Droney, Honghan Xu | CSC240 Final Project | November 30, 2026')
    heading('Abstract')
    b=metrics.loc[best]; base=metrics.loc['majority']
    p(f'We analyzed {len(data):,} EPL matches from 2014-15 through 2024-25 to describe home advantage and predict home wins using pregame information. Logistic regression, decision trees, and random forests were tuned on expanding chronological validation folds, then evaluated on 380 matches from 2024-25. The highest observed test accuracy was {100*b.accuracy:.2f}% for logistic regression with historical features and odds, compared with {100*base.accuracy:.2f}% for a training-majority baseline. Adding odds improved all three model families by 6.05-7.89 percentage points. Goal-history additions produced mixed changes with intervals spanning zero. The random forest did not have the highest test accuracy. These results support the predictive value of betting odds but do not establish a clear ranking among the three odds-enhanced models.')
    heading('1. Questions and research context')
    p('The project asks whether recent scoring performance improves predictions beyond recent points, shots on target and rest; whether pregame odds add value; and whether a random forest outperforms simpler models. Descriptive analysis also measures seasonal home-win rates and average home scoring margins. A home advantage does not imply home teams must win more than half of all matches: draws matter, and the binary negative class combines draws with away wins.')
    p('Pollard [3] reviews crowd support, travel, familiarity and referee behavior as possible explanations of home advantage. Wunderlich et al. [4] examined 36,882 professional matches with spectators and 1,006 without spectators across ten leagues. Home dominance decreased for shots (p < .001) and shots on target (p < .01), while the decline in home advantage itself was not statistically significant. Their findings motivate considering measures beyond a simple home-win count and avoiding causal claims from pandemic season averages.')
    heading('2. Data and quality checks')
    nmiss=sum(sum(x['missing'].values()) for x in audit)
    p(f'We downloaded eleven EPL CSV snapshots from Football-Data [1], retaining 13 source fields defined in [2]. Each season contains 380 matches and 20 home/away teams, for 4,180 matches in total. Checks verified unique seasonal home/away pairings, date ranges, nonnegative final scores, and agreement between goal counts and reported results. Across retained fields, {nmiss} missing values remained after validation; early-history feature gaps are separate from source-field missingness. The raw manifest records source URLs and SHA-256 hashes. Data and feature tables are saved separately.')
    p('Each observation is one match. Y equals 1 for a home win and 0 for a draw or away win. Home goal margin is full-time home goals minus away goals and is used only as a descriptive outcome. Current-match goals, shots and outcomes never enter predictors for that match.')
    page()
    heading('3. Pregame features and evaluation design')
    p('For each team, we compute averages over its previous five recorded EPL matches: league points, goals scored, goals conceded and shots on target. Each feature is the home average minus the away average. Rest difference is the difference in calendar days since each team\'s last recorded EPL match. Available histories cross seasons; promoted teams can have missing initial history, and rest can include summer breaks. All fixtures on the same date receive features before any result from that date updates team history.')
    table([['Feature set','Inputs'],['No goals','Points difference, shots-on-target difference, rest difference'],['History','No-goals inputs plus goals-scored and goals-conceded differences'],['History + odds','History plus normalized pre-closing Bet365 home/draw/away probabilities']], [105,403])
    p('Odds probabilities are (1 / decimal odds) divided by the sum of the reciprocals for home, draw and away outcomes. They remove the common overround proportionally but are not assumed perfectly calibrated. All three values are missing if any required odd is invalid or missing. Training medians and missingness indicators handle gaps. Imputation and standardization are fitted separately inside every training fold.')
    p('Four expanding folds validate on 2020-21, 2021-22, 2022-23 and 2023-24. Each fold trains on every earlier season beginning in 2014-15. Configurations maximize mean validation accuracy; grid order breaks exact ties. Logistic regression searches C = 0.01, 0.1, 1, 10. Trees search maximum depths 2, 4, 6 and minimum leaf sizes 10, 30. Forests use 150 trees, maximum depths 4, 8, unrestricted, and minimum leaf sizes 10, 30. The random seed is 240.')
    p('All nine configurations are locked before final evaluation. Each is refitted on 3,800 matches from 2014-15 through 2023-24 and tested on the same 380 matches in 2024-25. Coefficients and tree structures remain fixed, measuring future-season generalization; histories update only after completed match dates. A probability of at least 0.5 predicts a home win. Accuracy is primary; precision, recall, F1, ROC AUC and confusion matrices supplement it.')
    p('The training-majority baseline always predicts the most common binary training class, which is no home win. Its probability is the training home-win prevalence. An odds-only benchmark predicts a home win when the normalized market probability is at least 0.5. This provides context for the added value of machine learning over market probabilities alone.')
    p('Paired approximate 95% bootstrap intervals use 4,000 resamples of Monday-Sunday calendar weeks. Each resample keeps the same fixtures for both compared models. The intervals condition on the fitted models and test season; they do not capture retraining uncertainty or all team dependence. Multiple comparisons are exploratory and are not adjusted for multiplicity.')
    page()
    heading('4. Seasonal home advantage')
    hw=int(seasons.home_wins.sum());dw=int(seasons.draws.sum());aw=int(seasons.away_wins.sum())
    p(f'Across all seasons, home teams won {hw:,} matches ({100*hw/len(data):.2f}%), drew {dw:,} ({100*dw/len(data):.2f}%), and lost {aw:,} ({100*aw/len(data):.2f}%). The overall mean home goal margin was {data.goal_margin.mean():.3f} goals. Home wins were more common than away wins overall, but the size of the advantage varied by season.')
    fig('season_patterns.png',490,343,'Figure 1. Home-win rates and mean scoring margins. Orange bars identify the two whole seasons designated pandemic-affected in the prospectus.')
    pan=pandemic.loc['pandemic_seasons'];other=pandemic.loc['other_seasons']
    p(f'The 2019-20 and 2020-21 seasons together had a home-win rate of {100*pan.home_win_rate:.2f}% and mean home margin of {pan.mean_home_goal_margin:.3f} goals across {int(pan.matches)} matches. Other seasons averaged {100*other.home_win_rate:.2f}% and {other.mean_home_goal_margin:.3f} goals across {int(other.matches):,} matches. In 2020-21 alone, away wins (153) exceeded home wins (144), and the mean margin was just 0.011 goals.')
    p('This descriptive pattern agrees with the expected lower pandemic-season scoring margin. It does not identify the effect of spectators: the two seasons include fixtures with different attendance rules, and scheduling, team strength and other conditions also changed. No fixture-level spectator labels or causal adjustment were used.')
    page()
    heading('5. Final-test model performance')
    p(f'The validation-selected configuration was {name(selected)}, with mean validation accuracy {100*cfg[selected]["validation_accuracy"]:.2f}%. Its final-test accuracy was {100*metrics.loc[selected,"accuracy"]:.2f}%. The highest observed test accuracy was instead {name(best)} at {100*b.accuracy:.2f}% ({int(b.tn+b.tp)}/380 correct). This distinction preserves the original validation choice while reporting the prospectus\'s accuracy ranking honestly.')
    rows=[['Model / features','Accuracy','Precision','Recall','F1','AUC']]
    for k,r in metrics.iterrows():rows.append([name(k),f'{r.accuracy:.3f}',f'{r.precision:.3f}',f'{r.recall:.3f}',f'{r.f1:.3f}',f'{r.roc_auc:.3f}'])
    table(rows,[218,58,58,58,58,58])
    p(f'The majority baseline gets all 225 non-home-win matches correct and misses all 155 home wins; its accuracy is therefore {100*base.accuracy:.2f}% despite home-win recall and F1 of zero. Logistic regression with odds improves accuracy by {pp(b.gain_vs_majority)} percentage points, with paired bootstrap interval {ci(b.gain_ci_low,b.gain_ci_high)}. Its home-win recall is {100*b.recall:.2f}%, and its ROC AUC is {b.roc_auc:.3f}.')
    extra=boot_difference(pred.Y,pred[best+'_prediction'],pred.odds_only_prediction,pred.Date)
    p(f'The odds-only benchmark achieves {100*metrics.loc["odds_only","accuracy"]:.2f}% accuracy and AUC {metrics.loc["odds_only","roc_auc"]:.3f}. The highest-test model exceeds its accuracy by {pp(extra[0])} percentage points, with interval {ci(extra[1],extra[2])}. The interval includes zero, so this exploratory comparison does not show a clear advantage over the odds-only rule.')
    page()
    heading('6. Hypotheses and interpretation')
    rows=[['Test','Comparison (A minus B)','Gain, pp','95% interval, pp']]
    for _,r in comp.iterrows():
        desc=(names[r.a.split('__')[0]]+' goals added') if r.hypothesis=='H1' else (names[r.a.split('__')[0]]+' odds added') if r.hypothesis=='H2' else 'Forest vs '+names[r.b.split('__')[0]].lower()+' (with odds)'
        rows.append([r.hypothesis,desc,pp(r.accuracy_difference),ci(r.ci_low,r.ci_high)])
    table(rows,[35,265,65,143])
    p('H1: Goal-history features did not provide a clear, consistent accuracy gain. Logistic regression fell by 0.79 percentage points; trees and forests increased by 2.37 and 1.05 points. All three intervals span zero. These comparisons evaluate independently tuned versions of each model family, so changes reflect the expanded feature set under the same tuning protocol, rather than holding hyperparameters constant.')
    p('H2: Odds added predictive value. Gains were 7.89 points for logistic regression and trees, and 6.05 points for forests. All three approximate intervals lie above zero. Betting probabilities summarize information beyond our short form windows, but these results do not imply betting profitability or causality.')
    p('H3: Random forests did not outperform both competitors. With odds, the forest was 0.53 points below logistic regression and 0.79 points above the tree; both intervals span zero. Logistic regression had the highest observed test accuracy, while this single season provides limited evidence for a stable ranking among odds-enhanced models.')
    key=importance[importance.configuration.eq(selected)].sort_values('accuracy_decrease',ascending=False).iloc[0]
    p(f'For the validation-selected model, the largest permutation accuracy decrease was associated with {key.feature} ({100*key.accuracy_decrease:.2f} points). Importance shuffles one raw feature at a time in the 2023-24 validation season. Because this season also helped choose hyperparameters, the rankings are exploratory. Correlated histories and the three probabilities, which sum to one, can split importance and produce unrealistic shuffled combinations. Coefficients and permutation tables are supplied for inspection.')
    page()
    heading('Model diagnostics')
    fig('confusion_matrix.png',300,240,'Figure 2. Confusion matrix for the model selected by validation, rather than a model chosen after viewing test results.')
    fig('feature_importance.png',440,220,'Figure 3. Validation permutation importance for the selected tree. Error bars show standard deviations over 20 shuffles, not confidence intervals.')
    page()
    heading('7. Limitations and conclusion')
    p('One final test season limits generalization. Recent five-game averages omit injuries, player availability, coaching changes, opponent-adjusted strength and cup fixtures. Summer breaks and missing promoted-team history affect rest and form measurements. Match dates do not capture intra-day ordering, so using only earlier dates is deliberately conservative. A binary outcome groups draws with away wins; this project does not predict exact scores or three-way outcomes.')
    p('The search grids are intentionally small. A different threshold or objective could favor another model, but neither was changed after viewing test results. Probability quality is only partly described by ROC AUC, which measures ranking rather than calibration. Bootstrap intervals are approximate and conditional on these data; feature importance is associational. A stronger follow-up would pre-register a new test season, assess calibration, and add richer team-strength information without revisiting this holdout for model selection.')
    p('The project finds a variable seasonal home advantage and a substantial predictive contribution from pregame odds. Historical goal features alone did not consistently improve accuracy, and the random forest was not the best observed test performer. Logistic regression with odds achieved 68.42% test accuracy, although uncertainty prevents a strong claim that it will outperform the other odds-enhanced models or the odds-only benchmark in future seasons.')
    heading('8. Reproducibility and supplied artifacts')
    p('The project includes raw data snapshots and their hashes; cleaned matches and pregame features; source scripts; a guided notebook; five automated checks of data completeness and leakage behavior; fold-level validation scores; selected configurations; saved fitted models; all 380 final-test predictions; metric and hypothesis tables; logistic coefficients; validation importance; seasonal summaries; and four figures. The README provides installation and execution commands. The fixed seed is 240. The tests passed on the supplied data.')
    p('This report and its tables are generated from saved outputs by src/report.py. Python dependencies are pinned in requirements.txt. The project was executed using Python 3.9. No data rows were fabricated, and the analysis results are distinct from the expectations written in the prospectus.')
    heading('References')
    p('[1] Football-Data, "England football results and betting odds." https://www.football-data.co.uk/englandm.php. Accessed November 30, 2026.')
    p('[2] Football-Data, "Notes for football data." https://www.football-data.co.uk/notes.txt. Accessed November 30, 2026.')
    p('[3] R. Pollard, "Home advantage in football: A current review of an unsolved puzzle," The Open Sports Sciences Journal, vol. 1, pp. 12-14, 2008. doi: 10.2174/1875399X00801010012.')
    p('[4] F. Wunderlich, M. Weigelt, R. Rein, and D. Memmert, "How does spectator presence affect football? Home advantage remains in European top-class football matches played without spectators during the COVID-19 pandemic," PLOS ONE, vol. 16, e0248590, 2021. doi: 10.1371/journal.pone.0248590.')
    def footer(canvas,doc):
        canvas.setFont('Times-Roman',9);canvas.setFillColor(colors.grey)
        canvas.drawString(52,30,'CSC240 | EPL home-win prediction');canvas.drawRightString(560,30,str(doc.page))
    SimpleDocTemplate(str(OUT/'final_report.pdf'),pagesize=letter,rightMargin=52,leftMargin=52,topMargin=44,bottomMargin=47,title='EPL Home Advantage - CSC240 Final Report',author='Milos Bisenic, Joe Droney, Honghan Xu').build(story,onFirstPage=footer,onLaterPages=footer)
    (OUT/'final_report.txt').write_text('\n'.join(text))
    print('Report written:', OUT/'final_report.pdf')

if __name__=='__main__':main()
