"""Replay the two handover inputs and record explicit operational forecasts."""

import importlib.metadata
import platform
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import torch

from .common import ROOT, RESULTS, MODELS, configure, read_json, write_json, digest


def wilson_interval(successes, trials):
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z*z/trials
    middle = (p + z*z/(2*trials)) / denominator
    radius = z*np.sqrt(p*(1-p)/trials + z*z/(4*trials*trials)) / denominator
    return [float(max(0, middle-radius)), float(min(1, middle+radius))]


def handover():
    configure()
    for input_path, output in [('redteam_urls.csv','redteam_cli_scored.csv'),
                               ('examples/hdfs_20.csv','hdfs_20_scored.csv')]:
        command = [sys.executable, '-B', str(ROOT/'predict.py'), '--input', str(ROOT/input_path),
                   '--output', str(RESULTS/output)]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        print(completed.stdout.strip(), flush=True)
    thresholds = {}
    for name in ('url_cnn.pt','hdfs_gru.pt'):
        saved = torch.load(MODELS/name, map_location='cpu', weights_only=True)
        thresholds[name] = dict(threshold=saved['threshold'], label_one=saved['label_one'], sha256=digest(MODELS/name))
    for name in ('url_tfidf.joblib','hdfs_counts.joblib'):
        saved = joblib.load(MODELS/name)
        thresholds[name] = dict(threshold=saved['threshold'], label_one=saved['label_one'], sha256=digest(MODELS/name))
    write_json(MODELS/'thresholds.json', thresholds)
    url = pd.read_csv(RESULTS/'url_test_metrics.csv').set_index('model').loc['Char CNN']
    logs = pd.read_csv(RESULTS/'hdfs_test_metrics.csv')
    log_all = logs.loc[logs['model'].eq('GRU') & logs['subset'].eq('all')].iloc[0]
    log_unseen = logs.loc[logs['model'].eq('GRU') & logs['subset'].eq('unseen')].iloc[0]
    rows = []
    for case, result, prevalence, expected_auc, explanation in [
        ('new domains, same Test mixture',url,float(url['prevalence']),.95,
         'Planning estimate, not a new measurement. The formatting diagnostic and red team warn that raw Test PR-AUC is optimistic.'),
        ('email scenario, 1% phishing',url,.01,None,
         'Alert forecast assumes unchanged Test TPR/FPR at 1% phishing prevalence. PR-AUC is prevalence-sensitive and is not transferred numerically.'),
        ('new HDFS sequences, same log prevalence',log_unseen,float(log_all['prevalence']),
         round(float(log_unseen['pr_auc']),2) if pd.notna(log_unseen['pr_auc']) else None,
         'Unseen-sequence Test slice is the closest available proxy. Assumes the event vocabulary and failure process remain comparable.')]:
        recall, fpr = float(result['recall']),float(result['fpr'])
        rows.append(dict(case=case, assumed_positive_share=prevalence,
                         measured_reference_pr_auc=float(result['pr_auc']), expected_pr_auc=expected_auc,
                         alerts_per_10000=10000*(prevalence*recall+(1-prevalence)*fpr),
                         false_alerts_per_10000_inputs=10000*(1-prevalence)*fpr,
                         false_alerts_per_10000_negatives=10000*fpr, explanation=explanation))
    table=pd.DataFrame(rows)
    table.to_csv(RESULTS/'forecasts.csv', index=False)
    interval=wilson_interval(int(url['fp']),int(url['fp']+url['tn']))
    write_json(RESULTS/'handover.json', dict(hidden_casepack='Not provided; no hidden-case performance is claimed.',
               email_phishing_prevalence_assumption=.01, url_fpr_wilson_95=interval,
               url_false_alerts_per_10000_normals_wilson_95=[10000*x for x in interval],
               score_interpretation='Model score in [0,1], not a calibrated probability.',
               prediction_rule='alert = score >= Validation maximum-F1 threshold',
               model_bytes=sum(p.stat().st_size for p in MODELS.iterdir() if p.is_file())))
    packages=['numpy','pandas','scipy','scikit-learn','torch','matplotlib','joblib','threadpoolctl','nbformat','nbclient','ipykernel']
    write_json(RESULTS/'environment.json',dict(python=platform.python_version(),system=platform.platform(),
               packages={name:importlib.metadata.version(name) for name in packages},
               device='CPU',seed=42,threads=torch.get_num_threads()))
    count_unseen = logs.loc[logs['model'].eq('Event counts + LR') & logs['subset'].eq('unseen')].iloc[0]
    recommendation = 'the GRU' if log_unseen['pr_auc'] > count_unseen['pr_auc'] else 'the event-count baseline'
    email_false_alarms = 10000*.99*float(url['fpr'])
    brief = (
        'For email triage, start with the TF-IDF baseline under human review. Its held-out ranking is '
        'competitive with the CNN and it is simpler to maintain. Do not automatically block messages '
        f'from the CNN score. At an assumed one-percent phishing rate, its measured false-positive rate '
        f'projects about {email_false_alarms:.1f} false alarms per 10,000 emails, provided operating conditions stay comparable. '
        'That estimate is fragile: all five fictional legitimate URL strings triggered alerts, and removing '
        'formatting cues reduced baseline quality. For HDFS, trial '+recommendation+' in shadow mode based on '
        'the unseen-sequence comparison. Keep the Validation thresholds fixed during the trial. Next, collect '
        'recent legitimate domains and genuinely new log sequences, measure the alert workload, and test '
        'format-robust URL features before considering automatic enforcement.'
    )
    if not 100 <= len(brief.split()) <= 150:
        raise ValueError('CISO brief must contain 100-150 words.')
    (RESULTS/'ciso_brief.txt').write_text(brief+'\n',encoding='utf-8')
    return table.to_string(index=False)
