"""Evaluate ten hand-written reserved-domain strings against the frozen CNN."""

import pandas as pd
from .common import ROOT, RESULTS, MODELS, read_json, write_json, digest
from .inference import score_frame


def run_redteam():
    source=ROOT/'redteam_urls.csv'
    frame=pd.read_csv(source,keep_default_na=False)
    if len(frame)!=10 or frame['intent'].value_counts().to_dict()!={'phishing':5,'legitimate':5}:
        raise ValueError('The red team requires five declared phishing and five legitimate-intent strings.')
    if not frame['url'].str.contains('.invalid',regex=False).all():
        raise ValueError('Use reserved .invalid domains in this synthetic red-team file.')
    scored=score_frame(frame)
    scored['expected']=scored['intent'].map({'phishing':1,'legitimate':0})
    scored['fooled']=scored['alert'].ne(scored['expected'])
    scored.to_csv(RESULTS/'redteam_scored.csv',index=False)
    summary=dict(rows=len(scored),evasions=int((scored['intent'].eq('phishing')&scored['fooled']).sum()),
                  false_alarms=int((scored['intent'].eq('legitimate')&scored['fooled']).sum()),
                  threshold=read_json(RESULTS/'url_cnn.json')['threshold'],
                  source_sha256=digest(source),model_sha256=digest(MODELS/'url_cnn.pt'),
                  label_note='Declared synthetic intent; no website was visited or independently verified.')
    write_json(RESULTS/'redteam.json',summary)
    return scored
