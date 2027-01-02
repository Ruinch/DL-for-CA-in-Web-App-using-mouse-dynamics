"""Verify the current four-file submission and its unchanged baseline evidence."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import zipfile

import nbformat
import pandas as pd
import pypdfium2 as pdf

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/midterm_submission'


def check(condition,message):
    if not condition:raise AssertionError(message)


def digest(data):return hashlib.sha256(data).hexdigest()


def main():
    # Reuse the existing numerical/source/threshold verifier instead of adding
    # a second implementation of the scientific calculations.
    subprocess.run([sys.executable,str(ROOT/'tools/verify_midterm.py')],cwd=ROOT,check=True,capture_output=True,text=True)
    expected={'Midterm_Report.pdf','Midterm_baseline.zip','Midterm_notebook.html','Midterm_slides.pdf'}
    check({p.name for p in OUT.iterdir() if p.is_file()}==expected,'The submission folder must contain exactly four files.')
    snapshot=json.loads((ROOT/'docs/continuation/PRE_EXTENSION_SNAPSHOT.json').read_text())
    for name,sha in snapshot.items():check(digest((ROOT/name).read_bytes())==sha,f'Protected Midterm evidence changed: {name}')
    pages={name:len(pdf.PdfDocument(OUT/name)) for name in ['Midterm_Report.pdf','Midterm_slides.pdf']}
    check(pages['Midterm_Report.pdf']<=5,'Report exceeds five pages')
    check(3<=pages['Midterm_slides.pdf']<=5,'Slides must have three to five pages')
    documents={}
    for name in pages:
        document=pdf.PdfDocument(OUT/name)
        documents[name]='\n'.join(document[i].get_textpage().get_text_range() for i in range(len(document)))
        check(all(document[i].get_textpage().count_chars()>100 for i in range(len(document))),f'Empty page in {name}')
    text=documents['Midterm_Report.pdf']
    sections=['1 Key Contributions','2 Data and splits','3 Baselines','4 Extensions','Contribution statement','AI-use statement','References']
    positions=[text.find(section) for section in sections]
    check(min(positions)>=0 and positions==sorted(positions),'Report section order does not match the brief')
    results=pd.read_csv(ROOT/'results/midterm/baseline_results.csv')
    for row in results.itertuples():
        for field in ['pr_auc_ap','f1','precision','recall','fpr']:check(f'{getattr(row,field):.4f}' in text,f'Missing report metric: {row.model}/{field}')
        check(f'{row.train_seconds:.3f}' in text and f'{row.inference_seconds_per_1000:.6f}' in text,'Missing measured runtime')
    with zipfile.ZipFile(OUT/'Midterm_baseline.zip') as package:
        check(package.testzip() is None,'ZIP CRC failed')
        manifest=json.loads(package.read('PACKAGE_MANIFEST.json'))
        check(set(package.namelist())==set(manifest)|{'PACKAGE_MANIFEST.json'},'ZIP inventory differs from its manifest')
        for name,sha in manifest.items():
            check(digest(package.read(name))==sha,f'ZIP member mismatch: {name}')
            parts=name.lower().replace(' ','').replace('_','').split('/')
            check(not set(parts)&{'.git','.venv','assignment1','assignment2','__pycache__'},f'Protected/unnecessary member: {name}')
            check(not(name.startswith('data/') and name!='data/BALABIT_PROVENANCE.json'),'Raw dataset must remain outside the ZIP')
            if name.startswith('results/midterm/') or name in {'research/baselines.py','notebooks/Midterm_baselines.ipynb'}:
                check(digest(package.read(name))==digest((ROOT/name).read_bytes()),f'Packaged science changed: {name}')
        notebook=nbformat.reads(package.read('notebooks/Midterm_baselines.ipynb').decode('utf-8'),as_version=4)
        nbformat.validate(notebook);code=[cell for cell in notebook.cells if cell.cell_type=='code']
        check([c.execution_count for c in code]==list(range(1,len(code)+1)),'Notebook execution is incomplete/out of order')
        check(not any(o.output_type=='error' for c in code for o in c.outputs),'Notebook contains errors')
        for name in ['split_rows.csv','split_sessions.csv','split_manifest.json']:check(f'results/midterm/{name}' in manifest,f'Missing frozen membership: {name}')
        check(all(name in manifest for name in ['requirements.lock.txt','research/baselines.py','tools/prepare_balabit.py']),'Reproduction files missing')
    html=(OUT/'Midterm_notebook.html').read_text(encoding='utf-8')
    check(len(html)>10000 and 'Midterm baselines and M1 leakage audit' in html,'Wrong or empty HTML export')
    report={'passed':True,'edition':'current submission; original experiment preserved','pdf_pages':pages,
            'notebook_code_cells':len(code),'notebook_error_outputs':0,'zip_files':len(manifest)+1,
            'protected_original_files':len(snapshot),'baseline_evidence_unchanged':True,
            'individual_contribution_allocation_verified':False,'ai_policy_acceptance_confirmed':False,
            'upload_performed':False,'files':{name:{'bytes':(OUT/name).stat().st_size,'sha256':digest((OUT/name).read_bytes())} for name in sorted(expected)}}
    (ROOT/'docs/continuation/MIDTERM_SUBMISSION_VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
