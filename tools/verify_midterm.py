"""Check saved numerical evidence, notebook execution and submission boundaries."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

import nbformat
import numpy as np
import pandas as pd
import pypdfium2
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/midterm'


def check(condition,message):
    if not condition:raise AssertionError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-only',action='store_true',help='Verify source/numerical/notebook evidence without separate submission PDFs')
    args=parser.parse_args()
    manifest=json.loads((OUT/'split_manifest.json').read_text())
    config=json.loads((OUT/'experiment_config.json').read_text())
    check(not manifest['synthetic'],'Synthetic split')
    check(hashlib.sha256((ROOT/'research/baselines.py').read_bytes()).hexdigest()==config['source_sha256'],'Results were produced by a different baseline source')
    for filename,key in [('split_sessions.csv','split_sha256'),('split_rows.csv','rows_sha256')]:
        check(hashlib.sha256((OUT/filename).read_bytes()).hexdigest()==manifest[key],f'Hash mismatch: {filename}')
    cleaning=pd.read_csv(OUT/'cleaning_audit.csv')
    for row in cleaning.itertuples():
        path=ROOT/'data/Mouse-Dynamics-Challenge-master/training_files'/row.session
        check(hashlib.sha256(path.read_bytes()).hexdigest()==row.file_sha256,f'Source changed: {row.session}')
    fingerprint=hashlib.sha256(cleaning[['session','file_sha256']].to_csv(index=False).encode()).hexdigest()
    check(fingerprint==manifest['dataset_sha256'],'Source inventory fingerprint mismatch')
    members=pd.read_csv(OUT/'split_rows.csv')
    check(members.row_id.is_unique,'Duplicate membership row IDs')
    check(members.groupby('session').split.nunique().eq(1).all(),'Source session crosses primary splits')
    results=pd.read_csv(OUT/'baseline_results.csv')
    check(len(results)==3 and not results.synthetic_fixture.any(),'Invalid baseline table')
    checked=[]
    for row in results.itertuples():
        stem=('logistic' if row.model=='Logistic Regression' else 'mlp')+('' if row.split=='session' else '_random_rows')
        test=pd.read_csv(OUT/f'{stem}_test_predictions.csv')
        val=pd.read_csv(OUT/f'{stem}_validation_predictions.csv')
        membership=members['split' if row.split=='session' else 'random_split']
        for part,pred in [('validation',val),('test',test)]:
            expected=members.loc[membership==part,['row_id','claim','label']]
            check(set(pred.row_id)==set(expected.row_id),f'Prediction membership mismatch: {stem}/{part}')
            joined=pred.merge(expected,on='row_id',suffixes=('_actual','_expected'),validate='one_to_one')
            check((joined.claim_actual==joined.claim_expected).all() and (joined.label_actual==joined.label_expected).all(),'Prediction labels or claims changed')
        p,r,thresholds=precision_recall_curve(val.label,val.score)
        f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-15)
        expected_threshold=thresholds[np.flatnonzero(np.isclose(f,f.max(),rtol=0,atol=1e-12))[-1]]
        check(np.isclose(row.threshold,expected_threshold,rtol=0,atol=1e-14),f'Threshold not selected on validation: {stem}')
        predicted=(test.score>=row.threshold).astype(int)
        check(np.array_equal(test.prediction,predicted),f'Saved decisions disagree: {stem}')
        tn,fp,fn,tp=confusion_matrix(test.label,predicted,labels=[0,1]).ravel()
        calculated={'pr_auc_ap':average_precision_score(test.label,test.score),'f1':f1_score(test.label,predicted),
                    'precision':precision_score(test.label,predicted),'recall':recall_score(test.label,predicted),
                    'fpr':fp/(tn+fp),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
        for name,value in calculated.items():check(np.isclose(getattr(row,name),value,rtol=0,atol=1e-12),f'Metric mismatch: {stem}/{name}')
        checked.append(stem)
    notebook=nbformat.read(ROOT/'notebooks/Midterm_baselines.ipynb',as_version=4)
    nbformat.validate(notebook)
    code=[cell for cell in notebook.cells if cell.cell_type=='code']
    check(all(cell.execution_count is not None for cell in code),'Notebook has unexecuted cells')
    check(not any(o.output_type=='error' for cell in code for o in cell.outputs),'Notebook contains an error')
    check([c.execution_count for c in code]==list(range(1,len(code)+1)),'Notebook execution is out of order')
    pages={}
    if not args.research_only:
        pages={name:len(pypdfium2.PdfDocument(ROOT/'output/midterm'/name)) for name in ['Midterm_Report.pdf','Midterm_slides.pdf']}
        check(pages['Midterm_Report.pdf']<=5,'Report exceeds five pages')
        check(3<=pages['Midterm_slides.pdf']<=5,'Slides outside required range')
    archive=ROOT/'output/midterm/Midterm_baseline.zip'
    package_files=[];continuation_changes=[]
    check(archive.exists() or args.research_only,'Submission ZIP missing')
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            check(z.testzip() is None,'ZIP CRC check failed')
            package_files=z.namelist()
            package_manifest=json.loads(z.read('PACKAGE_MANIFEST.json'))
            mutable_continuation={'readme.md','START_HERE.md','docs/REPRODUCIBILITY.md',
                                  'docs/MIDTERM_PROTOCOL.md','tools/build_midterm_materials.py','tools/package_midterm.py',
                                  'web-demo/index.html','web-demo/style.css','web-demo/app.js','tools/verify_midterm.py'}
            for name,sha in package_manifest.items():
                check(hashlib.sha256(z.read(name)).hexdigest()==sha,f'Package member hash mismatch: {name}')
                current=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                if current!=sha and name in mutable_continuation:continuation_changes.append(name)
                else:check(current==sha,f'Frozen package evidence differs from workspace: {name}')
        for name in package_files:
            lower=name.lower().replace(' ','').replace('_','')
            check(not any(part in {'.git','.venv','assignment1','assignment2'} for part in lower.split('/')),f'Protected content in ZIP: {name}')
            check(not (name.startswith('data/') and name!='data/BALABIT_PROVENANCE.json'),'Unexpected raw recording')
        check('notebooks/Midterm_baselines.ipynb' in package_files,'Notebook missing from ZIP')
        check('results/midterm/split_rows.csv' in package_files,'Split rows missing from ZIP')
    report={'passed':True,'actual_source_sessions_verified':len(cleaning),'numerical_predictions_verified':checked,
            'executed_notebook_code_cells':len(code),'notebook_error_outputs':0,'pdf_pages':pages,
            'package_files':len(package_files),'synthetic_results':False,'frozen_split_unchanged':True,
            'allowed_post_midterm_workspace_changes':continuation_changes,
            'archive_self_integrity_verified':bool(package_files)}
    (ROOT/'docs/continuation/FINAL_VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
