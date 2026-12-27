"""Offline scoring. URL values are never passed to a network client."""

from pathlib import Path
import joblib
import numpy as np
import torch

from .common import MODELS, configure
from .urls import CharCNN, encode_urls
from .logs import LogGRU, encode_events, event_counts


def score_frame(frame, model='auto', models_dir=MODELS):
    configure()
    models_dir=Path(models_dir)
    columns=set(frame.columns)
    if ('url' in columns) == ('events' in columns):
        raise ValueError('Input must have exactly one of the columns url or events.')
    if {'score','alert'} & columns:
        raise ValueError('Input already contains score or alert; use the original input CSV.')
    if not len(frame):
        raise ValueError('Input CSV contains no rows.')
    kind='url' if 'url' in columns else 'events'
    selected=('cnn' if kind=='url' else 'gru') if model=='auto' else model
    if selected not in ({'cnn','tfidf'} if kind=='url' else {'gru','counts'}):
        raise ValueError('The selected model does not match the input column.')
    if selected in {'tfidf','counts'}:
        saved=joblib.load(models_dir/('url_tfidf.joblib' if selected=='tfidf' else 'hdfs_counts.joblib'))
        if selected=='tfidf':
            values=frame['url'].astype(str).str.strip()
            if values.eq('').any():raise ValueError('Empty URL values are not accepted.')
            matrix=saved['vectorizer'].transform(values)
        else:matrix=event_counts(frame['events'],saved['vocabulary'])
        scores=saved['model'].predict_proba(matrix)[:,1]
    else:
        from .common import network_scores
        saved=torch.load(models_dir/('url_cnn.pt' if selected=='cnn' else 'hdfs_gru.pt'),map_location='cpu',weights_only=True)
        vocabulary=saved['vocabulary']
        network=CharCNN(len(vocabulary)+2) if selected=='cnn' else LogGRU(len(vocabulary)+2)
        network.load_state_dict(saved['state_dict'])
        encode=encode_urls if selected=='cnn' else encode_events
        matrix,lengths,_=encode(frame[kind],vocabulary,saved['maximum_length'])
        scores=network_scores(network,matrix,lengths)
    if not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
        raise ValueError('The model returned invalid scores.')
    result=frame.copy()
    result['score']=scores
    result['alert']=(scores>=saved['threshold']).astype('int64')
    return result
