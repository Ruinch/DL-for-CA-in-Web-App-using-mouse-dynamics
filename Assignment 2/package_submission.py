"""Validate completed technical deliverables and build the Moodle ZIP."""

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
TEAM = 'Ersainov_Rashid'


def main():
    required = [
        'README.md', '.gitignore', 'requirements.txt', 'settings.json', 'predict.py', 'run.py', 'package_submission.py',
        'redteam_urls.csv', 'examples/hdfs_20.csv',
        'models/url_cnn.pt', 'models/url_tfidf.joblib',
        'models/hdfs_gru.pt', 'models/hdfs_counts.joblib', 'models/thresholds.json',
        'results/url_test_metrics.csv', 'results/redteam_scored.csv',
        'results/redteam_cli_scored.csv', 'results/hdfs_test_metrics.csv',
        'results/hdfs_order_test.csv', 'results/hdfs_error_cases.csv',
        'results/hdfs_case_templates.csv', 'results/hdfs_20_scored.csv',
        'results/forecasts.csv', 'results/ciso_brief.txt',
        f'DLC_A2_{TEAM}_report.pdf',
    ]
    names = ['01_urls_baseline', '02_char_cnn', '03_redteam', '04_hdfs_rnn', '05_handover']
    required += ['notebooks/' + name + '.ipynb' for name in names]
    missing = [name for name in required if not (ROOT/name).is_file()]
    if missing:
        raise SystemExit('Submission is incomplete; ZIP was not created. Missing:\n' + '\n'.join(missing))
    for name in names:
        notebook = json.loads((ROOT/'notebooks'/(name+'.ipynb')).read_text(encoding='utf-8'))
        for index,cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code' and cell['source']:
                if cell['execution_count'] is None or any(item['output_type']=='error' for item in cell.get('outputs',[])):
                    raise SystemExit(f'Notebook has an unexecuted or failed cell: {name}, cell {index}.')
    model_bytes = sum(path.stat().st_size for path in (ROOT/'models').iterdir() if path.is_file())
    if model_bytes >= 50_000_000:
        raise SystemExit('Final model artifacts exceed the 50 MB limit.')
    files = [ROOT/name for name in required]
    for directory, suffixes in [('detectors',{'.py'}), ('results',{'.json','.csv','.txt','.npz'})]:
        files.extend(path for path in (ROOT/directory).rglob('*') if path.is_file() and path.suffix in suffixes)
    manifest_path = ROOT/'results/submission_manifest.json'
    files = sorted(set(files)-{manifest_path}, key=lambda path:path.relative_to(ROOT).as_posix())
    for path in files:
        relative=path.relative_to(ROOT)
        if any(part in {'data','.venv','work','__pycache__','.git'} for part in relative.parts) or 'casepack' in path.name.lower():
            raise SystemExit(f'Excluded content entered the file list: {relative}')
    manifest = {}
    for path in files:
        with path.open('rb') as handle:
            manifest[path.relative_to(ROOT).as_posix()] = hashlib.file_digest(handle,'sha256').hexdigest()
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    files += [manifest_path]
    output=ROOT/f'DLC_A2_{TEAM}.zip'
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in files:
            archive.write(path,path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('ZIP integrity verification failed.')
    print(f'Created {output.name}: {output.stat().st_size:,} bytes; model artifacts {model_bytes:,} bytes.')
    print('Review the final report contribution appendix before uploading. No upload or deployment was performed.')


if __name__ == '__main__':
    main()
