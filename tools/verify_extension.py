"""Recalculate extension evidence without training or changing the frozen Midterm."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.baselines import metrics
from research.dataset import prepare_cache
from research.extension import calibrate
from research.decision import DecisionEngine,Policy


def check(condition,message):
    if not condition:raise AssertionError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(root=ROOT):
    root=Path(root);out=root/'results/extension_v1'
    snapshot=json.loads((root/'docs/continuation/PRE_EXTENSION_SNAPSHOT.json').read_text())
    for path,expected in snapshot.items():check(sha(root/path)==expected,f'Protected Midterm changed: {path}')
    config=json.loads((out/'experiment_config.json').read_text())
    artifact_path=root/'docs/continuation/EXTENSION_ARTIFACT_MANIFEST.json'
    if artifact_path.exists():
        for path,expected in json.loads(artifact_path.read_text()).items():check(sha(root/path)==expected,f'Extension evidence changed: {path}')
    for name,expected in config['source_hashes'].items():
        if name!='decision.py':check(sha(root/'research'/name)==expected,f'Training source changed: {name}')
    members,index,sequences,features,manifest=prepare_cache(root)
    check(config['split_rows_sha256']==manifest['rows_sha256'],'Different cohort')
    train=index.loc[index.split=='train','position'].to_numpy()
    mean=sequences[train].mean(axis=(0,2),keepdims=True)
    std=np.maximum(sequences[train].std(axis=(0,2),keepdims=True),1e-6)
    bundle=torch.load(out/'cnn.pt',map_location='cpu',weights_only=True)
    np.testing.assert_array_equal(bundle['mean'].numpy(),mean)
    np.testing.assert_array_equal(bundle['std'].numpy(),std)
    normalization=json.loads((out/'normalization.json').read_text())
    np.testing.assert_allclose(normalization['mean'],mean.flatten(),rtol=0,atol=1e-12)
    np.testing.assert_allclose(normalization['std'],std.flatten(),rtol=0,atol=1e-12)
    check(normalization['training_source_windows']==len(train),'Wrong normalization population')
    calibration=json.loads((out/'calibration.json').read_text())
    comparison=pd.read_csv(out/'model_comparison.csv');per_account=pd.read_csv(out/'per_account_metrics.csv')
    checked=[];numerical=['pr_auc_ap','f1','precision','recall','fpr','tn','fp','fn','tp']
    for model,cal in calibration.items():
        for partition in ['validation','test']:
            # Per-account FPR thresholds may use nextafter(score, +inf). The
            # default fast CSV parser can erase that one-ULP separation.
            frame=pd.read_csv(out/f'{model}_{partition}_predictions.csv',float_precision='round_trip')
            expected=members.loc[members.split==partition].set_index('row_id').sort_index()
            actual=frame.set_index('row_id').sort_index()
            check(actual.index.is_unique and actual.index.equals(expected.index),f'Prediction cohort: {model}/{partition}')
            for column in ['window_id','session','source_account','claim','label','position']:
                check(np.array_equal(actual[column],expected[column]),f'Prediction metadata: {model}/{column}')
            check(np.isfinite(frame[['score','predictive_entropy','mutual_information','probability_std']]).all().all(),'Nonfinite evidence')
            check(frame.score.between(0,1).all(),'Probability outside [0,1]')
            check((frame.mutual_information>=0).all() and (frame.mutual_information<=frame.predictive_entropy+1e-10).all(),'Invalid MI bounds')
            np.testing.assert_array_equal(frame.prediction_f1,(frame.score>=cal['global_f1_threshold']).astype(int))
            np.testing.assert_allclose(frame.threshold_fpr05,frame.claim.map(cal['per_account_fpr05']),rtol=0,atol=1e-14)
            np.testing.assert_array_equal(frame.prediction_fpr05,(frame.score>=frame.threshold_fpr05).astype(int))
            if partition=='validation':
                recalibrated=calibrate(frame)
                for key in ['global_f1_threshold','per_account_fpr05','mi_genuine_q90']:
                    if isinstance(cal[key],dict):
                        for claim,value in cal[key].items():check(np.isclose(value,recalibrated[key][claim],rtol=0,atol=1e-12),f'Validation calibration: {model}/{claim}/{key}')
                    else:check(np.isclose(cal[key],recalibrated[key],rtol=0,atol=1e-12),f'Validation threshold: {model}')
                for claim,group in frame.loc[frame.label==0].groupby('claim'):
                    check((group.score>=cal['per_account_fpr05'][claim]).mean()<=.05+1e-12,'Validation FPR target violated')
            else:
                for mode in ['validation_f1','per_account_fpr05']:
                    threshold=cal['global_f1_threshold'] if mode=='validation_f1' else frame.threshold_fpr05.to_numpy()
                    calculated=metrics(frame.label.to_numpy(),frame.score.to_numpy(),threshold)
                    row=comparison.loc[(comparison.model==model)&(comparison.operating_point==mode)].iloc[0]
                    for column in numerical:check(np.isclose(row[column],calculated[column],rtol=0,atol=1e-12),f'Test metric: {model}/{mode}/{column}')
                    for claim,group in frame.groupby('claim'):
                        threshold=cal['global_f1_threshold'] if mode=='validation_f1' else cal['per_account_fpr05'][claim]
                        calculated=metrics(group.label.to_numpy(),group.score.to_numpy(),threshold)
                        row=per_account.loc[(per_account.model==model)&(per_account.operating_point==mode)&(per_account.claim==claim)].iloc[0]
                        for column in numerical:check(np.isclose(row[column],calculated[column],rtol=0,atol=1e-12),f'Account metric: {model}/{claim}/{column}')
            checked.append(f'{model}/{partition}')
    # Check stopping/checkpoint semantics using recorded validation curves.
    for model,patience in [('mlp',20),('cnn',7)]:
        curves=pd.read_csv(out/f'{model}_learning_curves.csv');diagnostics=pd.read_csv(out/f'{model}_training_diagnostics.csv')
        for row in diagnostics.itertuples():
            history=curves.loc[curves.claim==row.claim].sort_values('epoch');best=np.inf;stale=0;best_epoch=None
            for point in history.itertuples():
                if point.validation_loss<best-1e-4:best=point.validation_loss;best_epoch=point.epoch;stale=0
                else:stale+=1
            check(best_epoch==row.best_epoch and len(history)==row.epochs_run,'Checkpoint epoch mismatch')
            check(np.isclose(best,row.best_validation_loss,rtol=0,atol=1e-12),'Checkpoint validation loss mismatch')
            check(bool(row.stopped_by_patience)==(stale>=patience),'Stopping reason mismatch')
    # Replay saved evidence with current causal decision semantics; no model calls.
    policy_dir=out/'policy_v2';traces=pd.read_csv(policy_dir/'policy_traces.csv',float_precision='round_trip')
    episodes=pd.read_csv(policy_dir/'policy_episodes.csv');reconstructed=[]
    for (partition,model,claim,scenario),group in traces.groupby(['partition','model','claim','scenario'],sort=True):
        group=group.sort_values('window');cal=calibration[model]
        engine=DecisionEngine(Policy(cal['per_account_fpr05'][claim],cal['mi_genuine_q90'][claim] if model=='cnn_mc' else float('inf')))
        first=None
        for row in group.itertuples():
            result=engine.update(row.score,row.mutual_information,row.end_seconds,window_start=row.start_seconds)
            for field in ['decision','reason','mismatch_streak','deferred_windows']:check(result[field]==getattr(row,field),f'Replay decision: {model}/{claim}/{scenario}/{row.window}')
            if first is None and row.decision=='Reauthenticate':first=row.window
        marker=10 if scenario=='takeover' else 0
        premature=bool(first is not None and scenario=='takeover' and first<marker)
        row=episodes.loc[(episodes.partition==partition)&(episodes.model==model)&(episodes.claim==claim)&(episodes.scenario==scenario)].iloc[0]
        check(bool(row.false_request)==(first is not None and scenario=='genuine'),'False-request episode mismatch')
        check(bool(row.premature_request)==premature,'Premature request mismatch')
        check(bool(row.detected)==(first is not None and scenario!='genuine' and not premature),'Takeover detection mismatch')
        check(group.source_session.map(dict(zip(index.session,index.split))).eq(partition).all(),'Replay crosses partitions')
        check(np.array_equal(group.label,(group.source_account!=claim).astype(int)),'Replay claim changed')
        reconstructed.append((partition,model,claim,scenario))
    # Constant MI cannot provide partial-coverage rejection rankings.
    risk=pd.read_csv(out/'risk_coverage.csv')
    check(risk.loc[(risk.model!='cnn_mc')&(risk.uncertainty=='mutual_information'),'coverage'].eq(1).all(),'Arbitrary rejection on constant MI')
    deployment=json.loads((policy_dir/'deployment.json').read_text());summary=pd.read_csv(policy_dir/'policy_comparison.csv')
    for row in summary.itertuples():
        group=episodes.loc[(episodes.partition==row.partition)&(episodes.model==row.model)]
        genuine=group.loc[group.scenario=='genuine'];takeovers=group.loc[group.scenario=='takeover']
        expected={'false_request_episode_rate':genuine.false_request.mean(),'takeover_detection_rate':takeovers.detected.mean(),
                  'premature_request_rate':takeovers.premature_request.mean(),
                  'median_detected_delay_windows':takeovers.loc[takeovers.detected,'delay_windows'].median(),
                  'mean_collect_fraction':group.collect_fraction.mean()}
        for column,value in expected.items():check(np.isclose(getattr(row,column),value,rtol=0,atol=1e-12,equal_nan=True),f'Policy summary: {row.model}/{column}')
    validation=summary.loc[summary.partition=='validation'].copy()
    preferences={'cnn_deterministic':0,'logistic_midterm':1,'mlp_validation':2,'mlp_midterm':3,'cnn_mc':4}
    validation['preference']=validation.model.map(preferences)
    selected=validation.sort_values(['false_request_episode_rate','takeover_detection_rate','preference'],ascending=[True,False,True]).iloc[0].model
    check(deployment['default_model']==selected and deployment['selected_on']=='validation only','Default selection mismatch')
    return {'passed':True,'protected_midterm_files':len(snapshot),'raw_source_sessions':int(index.session.nunique()),
            'unique_training_normalization_windows':len(train),'prediction_files_verified':checked,
            'per_account_metric_rows':len(per_account),'policy_episodes_reconstructed':len(reconstructed),
            'policy_version':'v2_decision_time','policy_source_sha256':sha(root/'research/decision.py'),
            'policy_correction_after_initial_run':True,'default_model':selected,'browser_domain_validated':False}


if __name__=='__main__':
    report=verify()
    import nbformat
    notebook=nbformat.read(ROOT/'notebooks/Research_extension.ipynb',as_version=4);nbformat.validate(notebook)
    code=[cell for cell in notebook.cells if cell.cell_type=='code']
    check([c.execution_count for c in code]==list(range(1,len(code)+1)),'Extension notebook has missing/out-of-order execution')
    check(not any(o.output_type=='error' for c in code for o in c.outputs),'Extension notebook contains errors')
    html=ROOT/'output/research_extension/Research_extension.html'
    check(html.is_file() and html.stat().st_size>10000,'Executed HTML export missing')
    report.update({'executed_notebook_code_cells':len(code),'notebook_error_outputs':0,
                   'notebook_plot_outputs':sum('image/png' in o.get('data',{}) for c in code for o in c.outputs),
                   'html_export_bytes':html.stat().st_size})
    destination=ROOT/'docs/continuation/EXTENSION_VERIFICATION.json'
    destination.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
