"""Package the verified Midterm snapshot with a self-contained current baseline README."""
from pathlib import Path
import argparse,hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=ROOT/'output/midterm_submission');args=parser.parse_args()
    target=args.out.resolve()
    if not target.is_relative_to(ROOT/'output') or target==ROOT/'output/midterm':raise ValueError('Preserve the historical Midterm folder.')
    source=ROOT/'output/midterm/Midterm_baseline.zip'
    protected=json.loads((ROOT/'docs/continuation/PRE_EXTENSION_SNAPSHOT.json').read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest()!=protected['output/midterm/Midterm_baseline.zip']:raise RuntimeError('Historical baseline ZIP changed.')
    with zipfile.ZipFile(source) as package:
        original=json.loads(package.read('PACKAGE_MANIFEST.json'))
        contents={name:package.read(name) for name in original}
        for name,expected in original.items():
            if hashlib.sha256(contents[name]).hexdigest()!=expected:raise RuntimeError(f'Invalid historical member: {name}')
    readme=(ROOT/'docs/MIDTERM_PACKAGE_README.md').read_bytes()
    contents['readme.md']=readme
    contents['START_HERE.md']=b'# Start here\n\nRead readme.md, then open notebooks/Midterm_baselines.ipynb. This is the baseline-stage package.\n'
    contents['docs/REPRODUCIBILITY.md']=readme
    manifest={name:hashlib.sha256(data).hexdigest() for name,data in contents.items()}
    target.mkdir(parents=True,exist_ok=True);destination=target/'Midterm_baseline.zip'
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as package:
        for name,data in contents.items():package.writestr(name,data)
        package.writestr('PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'file':str(destination),'files':len(contents)+1,'bytes':destination.stat().st_size,'scientific_members_unchanged':True},indent=2))

if __name__=='__main__':main()
