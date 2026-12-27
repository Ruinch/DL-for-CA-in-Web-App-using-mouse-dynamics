"""Download source archives or run one reproducible assignment stage."""

import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent


def download(dataset):
    from detectors.common import digest, write_json
    raw = ROOT / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    sources = {
        'urls': ('https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip', 'phiusiil.zip'),
        'hdfs': ('https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1', 'HDFS_v1.zip'),
    }
    url, name = sources[dataset]
    archive = raw / name
    if not archive.exists():
        partial = archive.with_suffix('.partial')
        request = urllib.request.Request(url, headers={'User-Agent': 'DLC-Assignment2/1.0'})
        print('Downloading source dataset:', url, flush=True)
        with urllib.request.urlopen(request, timeout=45) as response, partial.open('wb') as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        if not zipfile.is_zipfile(partial):
            raise ValueError('The response is not a ZIP archive. The partial file was not used.')
        partial.replace(archive)
    if dataset == 'urls' and digest(archive) != '0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a':
        raise ValueError('The PhiUSIIL archive differs from the reference download. Review the source before changing the checksum.')
    if dataset == 'hdfs':
        with archive.open('rb') as handle:
            md5 = hashlib.file_digest(handle, 'md5').hexdigest()
        if md5 != '76a24b4d9a6164d543fb275f89773260':
            raise ValueError('HDFS archive MD5 differs from the checksum published on the linked Loghub Zenodo record.')
    with zipfile.ZipFile(archive) as source:
        names = ['PhiUSIIL_Phishing_URL_Dataset.csv'] if dataset == 'urls' else [
            'Event_traces.csv', 'anomaly_label.csv', 'HDFS.log_templates.csv']
        destination = raw if dataset == 'urls' else raw / 'hdfs'
        destination.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in names:
            matches = [member for member in source.namelist() if Path(member).name == name]
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one archive member named {name}, got {matches}.')
            target = destination / name
            with source.open(matches[0]) as input_file, target.open('wb') as output:
                shutil.copyfileobj(input_file, output)
            hashes[name] = digest(target)
        write_json(raw / (dataset + '_source.json'), dict(url=url, archive_sha256=digest(archive), files=hashes))
    print('Prepared source files in', destination, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['download-urls', 'download-hdfs', 'urls', 'cnn', 'redteam', 'hdfs', 'handover', 'check'])
    args = parser.parse_args()
    if args.stage.startswith('download-'):
        download(args.stage.removeprefix('download-'))
        return
    from detectors.common import configure
    configure()
    if args.stage == 'urls':
        from detectors.urls import prepare_urls, train_baseline
        prepare_urls(); print(train_baseline())
    elif args.stage == 'cnn':
        from detectors.urls import train_cnn, evaluate_urls
        print(train_cnn()); print(evaluate_urls().to_string(index=False))
    elif args.stage == 'redteam':
        from detectors.redteam import run_redteam
        print(run_redteam().to_string(index=False))
    elif args.stage == 'hdfs':
        from detectors.logs import prepare_hdfs, train_logs, evaluate_logs
        print(prepare_hdfs()); print(train_logs()); print(evaluate_logs().to_string(index=False))
    elif args.stage == 'handover':
        from detectors.handover import handover
        print(handover())
    else:
        from detectors.checks import check
        check()


if __name__ == '__main__':
    main()
