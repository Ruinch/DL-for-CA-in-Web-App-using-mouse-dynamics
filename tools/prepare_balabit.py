"""Verify and extract the exact official Balabit archive used by this experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request

from restore_research_archive import restore

ROOT=Path(__file__).resolve().parents[1]
URL='https://github.com/balabit/Mouse-Dynamics-Challenge/archive/refs/heads/master.zip'
EXPECTED_SHA256='7858b7abffc5a8b34524dc96b47371ed2c9179f50a06487ff02b243fe8ccbc27'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,help='An already downloaded official ZIP. Avoids network access.')
    args=parser.parse_args()
    destination=ROOT/'data';destination.mkdir(exist_ok=True)
    archive=args.archive or destination/'balabit-source.zip'
    if not archive.is_file():
        if args.archive:raise FileNotFoundError(archive)
        partial=archive.with_suffix('.part')
        try:
            with urllib.request.urlopen(URL,timeout=30) as response,partial.open('wb') as output:
                while block:=response.read(1024*1024):output.write(block)
            partial.replace(archive)
        except (OSError,urllib.error.URLError) as exc:
            partial.unlink(missing_ok=True)
            raise RuntimeError('Download unavailable. Use the official repository Download ZIP control, then pass --archive PATH.') from exc
    actual=hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual!=EXPECTED_SHA256:raise RuntimeError('Archive hash differs from the frozen source. Do not silently change the benchmark.')
    result=restore(archive,destination,apply=True)
    print(json.dumps({'dataset':str(destination/'Mouse-Dynamics-Challenge-master'),'archive_sha256':actual,'verified_files':len(result['files'])},indent=2))


if __name__=='__main__':main()
