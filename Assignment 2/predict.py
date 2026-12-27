"""Score a CSV containing url or events, preserving its rows and original columns."""

import argparse
from pathlib import Path
import os

os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--model',choices=['auto','cnn','tfidf','gru','counts'],default='auto')
    parser.add_argument('--models-dir',type=Path,default=Path(__file__).resolve().parent/'models')
    args=parser.parse_args()
    import pandas as pd
    from detectors.inference import score_frame
    frame=pd.read_csv(args.input,dtype=str,keep_default_na=False)
    scored=score_frame(frame,args.model,args.models_dir)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    scored.to_csv(args.output,index=False)
    print(f'Scored {len(scored)} rows; alerts={int(scored.alert.sum())}; output={args.output}',flush=True)


if __name__=='__main__':
    main()
