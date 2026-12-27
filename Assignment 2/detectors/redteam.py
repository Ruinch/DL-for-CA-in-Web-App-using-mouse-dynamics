"""Evaluate ten hand-written reserved-domain strings against the frozen CNN."""

import pandas as pd
from urllib.parse import urlsplit, urlunsplit
import numpy as np
from .common import ROOT, RESULTS, MODELS, read_json, write_json, digest
from .inference import score_frame


def run_redteam():
    source=ROOT/'redteam_urls.csv'
    frame=pd.read_csv(source,keep_default_na=False)
    if len(frame)!=10 or frame['intent'].value_counts().to_dict()!={'phishing':5,'legitimate':5}:
        raise ValueError('The red team requires five declared phishing and five legitimate-intent strings.')
    if not frame['url'].map(lambda value:(urlsplit(value).hostname or '').endswith('.invalid')).all():
        raise ValueError('Use reserved .invalid domains in this synthetic red-team file.')
    scored=score_frame(frame)
    scored['expected']=scored['intent'].map({'phishing':1,'legitimate':0})
    scored['fooled']=scored['alert'].ne(scored['expected'])
    scored.to_csv(RESULTS/'redteam_scored.csv',index=False)
    evasions=frame.loc[frame['intent'].eq('phishing')].copy()
    prefixes=evasions.copy();prefixes['url']=prefixes['url'].str.slice(stop=75)
    prefix_scores=score_frame(prefixes)['score'].to_numpy()
    controls=evasions.copy()
    def short_userinfo(value):
        parsed=urlsplit(value)
        username=parsed.username or ''
        if username.endswith('a'*60):username=username[:-60]
        return urlunsplit((parsed.scheme,username+'@'+parsed.hostname,parsed.path,parsed.query,parsed.fragment))
    controls['url']=controls['url'].map(short_userinfo)
    control_scores=score_frame(controls)['score'].to_numpy()
    full_scores=scored.loc[scored['intent'].eq('phishing'),'score'].to_numpy()
    assert np.allclose(full_scores,prefix_scores,atol=1e-7)
    pd.DataFrame(dict(url=evasions['url'].to_list(),full_score=full_scores,
                     retained_prefix_score=prefix_scores,short_userinfo_url=controls['url'].to_list(),
                     short_userinfo_score=control_scores)).to_csv(RESULTS/'redteam_controls.csv',index=False)
    summary=dict(rows=len(scored),evasions=int((scored['intent'].eq('phishing')&scored['fooled']).sum()),
                  false_alarms=int((scored['intent'].eq('legitimate')&scored['fooled']).sum()),
                  threshold=read_json(RESULTS/'url_cnn.json')['threshold'],
                  source_sha256=digest(source),model_sha256=digest(MODELS/'url_cnn.pt'),
                  label_note='Declared synthetic intent; no website was visited or independently verified.')
    write_json(RESULTS/'redteam.json',summary)
    return scored
