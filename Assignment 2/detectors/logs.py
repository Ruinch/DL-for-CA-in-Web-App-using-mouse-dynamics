"""Block-disjoint HDFS evaluation with an event-count baseline and packed GRU."""

import re
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .common import (ROOT, DATA, RESULTS, MODELS, FIGURES, configure, settings, read_json,
                     write_json, digest, metrics, threshold_max_f1, fit_network,
                     network_scores, learning_plot)


def parse_events(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        items = list(value)
    else:
        text = str(value).strip()
        items = re.split(r'[\s,]+', text.strip('[]()').replace('"', '').replace("'", ''))
        items = [item for item in items if item]
    if not items:
        raise ValueError('An event sequence cannot be empty.')
    events = []
    for item in items:
        token = str(item).strip().upper()
        if not re.fullmatch(r'E?\d+', token):
            raise ValueError(f'Invalid event ID: {token!r}. Expected E5 or an integer ID.')
        events.append('E' + str(int(token.removeprefix('E'))))
    return events


class LogGRU(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 16, padding_idx=0)
        self.gru = nn.GRU(16, 64, batch_first=True)
        self.output = nn.Linear(64, 1)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.output(hidden[-1]).squeeze(-1)


def encode_events(sequences, vocabulary, maximum):
    matrix = np.zeros((len(sequences), maximum), dtype='int64')
    lengths = np.empty(len(sequences), dtype='int64')
    unknown = total = truncated = 0
    for row, sequence in enumerate(sequences):
        sequence = parse_events(sequence)
        truncated += len(sequence) > maximum
        indices = [vocabulary.get(event, 1) for event in sequence[:maximum]]
        matrix[row, :len(indices)] = indices
        lengths[row] = len(indices)
        unknown += indices.count(1)
        total += len(indices)
    return matrix, lengths, dict(rows=len(sequences), truncated=int(truncated), unknown_events=unknown,
                                encoded_events=total, unknown_share=unknown / total if total else 0.0)


def event_counts(sequences, vocabulary):
    # Column 0 counts unknown events. Padding is never counted.
    matrix = np.zeros((len(sequences), len(vocabulary) + 1), dtype='float64')
    for row, sequence in enumerate(sequences):
        for event in parse_events(sequence):
            matrix[row, vocabulary.get(event, 1) - 1] += 1
    return matrix


def load_parts():
    frame = pd.read_csv(DATA / 'prepared/hdfs.csv', dtype={'BlockId': str}, keep_default_na=False)
    return {name: frame.loc[frame['split'].eq(name)].reset_index(drop=True)
            for name in ('train', 'validation', 'test')}


def prepare_hdfs():
    config = configure()
    destination = DATA / 'prepared/hdfs.csv'
    if destination.exists() and (RESULTS / 'hdfs_audit.json').exists():
        return read_json(RESULTS / 'hdfs_audit.json')
    directory = DATA / 'raw/hdfs'
    traces = pd.read_csv(directory / 'Event_traces.csv', usecols=['BlockId', 'Features'], dtype=str, keep_default_na=False)
    labels = pd.read_csv(directory / 'anomaly_label.csv', dtype=str, keep_default_na=False)
    if traces['BlockId'].duplicated().any() or labels['BlockId'].duplicated().any():
        raise ValueError('A block ID occurs more than once in an HDFS input file.')
    labels['y'] = labels['Label'].str.strip().str.lower().map({'normal': 0, 'anomaly': 1})
    if labels['y'].isna().any():
        raise ValueError('Unrecognized anomaly label.')
    frame = traces.merge(labels[['BlockId', 'y']], on='BlockId', how='inner', validate='one_to_one')
    if len(frame) != len(traces) or len(frame) != len(labels):
        raise ValueError('The event traces and label file do not have identical block IDs.')
    original_rows, original_anomalies = len(frame), int(frame['y'].sum())
    selected, _ = train_test_split(np.arange(len(frame)), train_size=config['hdfs_sample_size'],
                                   stratify=frame['y'], random_state=config['seed'])
    frame = frame.iloc[selected].reset_index(drop=True)
    frame['events'] = frame['Features'].map(lambda value: ' '.join(parse_events(value)))
    frame['length'] = frame['events'].str.split().str.len()
    train, rest = train_test_split(np.arange(len(frame)), test_size=.30, stratify=frame['y'], random_state=config['seed'])
    validation, test = train_test_split(rest, test_size=.50, stratify=frame.iloc[rest]['y'], random_state=config['seed'])
    frame['split'] = ''
    indices = {'train': train, 'validation': validation, 'test': test}
    groups, rows = {}, []
    for name, chosen in indices.items():
        frame.loc[chosen, 'split'] = name
        groups[name] = set(frame.iloc[chosen]['BlockId'])
        rows.append(dict(split=name, blocks=len(chosen), anomalies=int(frame.iloc[chosen]['y'].sum()),
                         anomaly_share=float(frame.iloc[chosen]['y'].mean())))
    overlap = {f'{a}/{b}': len(groups[a] & groups[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]}
    assert not any(overlap.values())
    train_sequences = set(frame.loc[frame['split'].eq('train'), 'events'])
    frame['seen_in_train'] = frame['events'].isin(train_sequences)
    all_events = sorted({event for sequence in frame['events'] for event in sequence.split()}, key=lambda value:int(value[1:]))
    train_lengths = frame.loc[frame['split'].eq('train'), 'length']
    maximum = int(np.ceil(train_lengths.quantile(config['length_quantile'])))
    test_frame = frame.loc[frame['split'].eq('test')]
    audit = dict(full_blocks=original_rows, full_anomalies=original_anomalies,
                 sampled_blocks=len(frame), sampled_anomalies=int(frame['y'].sum()),
                 length_median=float(frame['length'].median()), length_p95=float(frame['length'].quantile(.95)),
                 length_maximum=int(frame['length'].max()), train_length_limit=maximum,
                 distinct_event_ids=len(all_events), domain='HDFS block IDs', block_overlap=overlap,
                 test_seen=int(test_frame['seen_in_train'].sum()), test_unseen=int((~test_frame['seen_in_train']).sum()),
                 distinct_train_sequences=len(train_sequences),
                 repeated_sample_sequences=int(frame['events'].duplicated().sum()),
                 source_sha256={p.name:digest(p) for p in directory.glob('*.csv')})
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame[['BlockId','events','y','length','split','seen_in_train']].to_csv(destination,index=False)
    frame[['BlockId','y','split','seen_in_train']].to_csv(DATA / 'prepared/hdfs_split_manifest.csv.gz',index=False)
    pd.DataFrame(rows).to_csv(RESULTS / 'hdfs_splits.csv',index=False)
    write_json(RESULTS / 'hdfs_audit.json',audit)
    return audit


def train_logs():
    config = configure()
    if (RESULTS / 'hdfs_gru.json').exists():
        return read_json(RESULTS / 'hdfs_gru.json')
    prepare_hdfs()
    parts = load_parts();training,validation = parts['train'],parts['validation']
    vocabulary = {event:index+2 for index,event in enumerate(sorted(
        {event for sequence in training['events'] for event in sequence.split()},key=lambda value:int(value[1:])))}
    train_counts = event_counts(training['events'],vocabulary)
    validation_counts = event_counts(validation['events'],vocabulary)
    baseline = LogisticRegression(class_weight='balanced',C=1.,solver='lbfgs',max_iter=1000,random_state=config['seed'])
    with threadpool_limits(limits=config['cpu_threads']):
        baseline.fit(train_counts,training['y'])
        validation_scores = baseline.predict_proba(validation_counts)[:,1]
    baseline_threshold = threshold_max_f1(validation['y'],validation_scores)
    joblib.dump(dict(vocabulary=vocabulary,model=baseline,threshold=baseline_threshold,seed=config['seed'],label_one='anomaly'),
                 MODELS / 'hdfs_counts.joblib',compress=3)
    write_json(RESULTS / 'hdfs_baseline.json',dict(validation_metrics=metrics(validation['y'],validation_scores,baseline_threshold),
                 threshold=baseline_threshold,iterations=int(baseline.n_iter_.max())))
    maximum = read_json(RESULTS / 'hdfs_audit.json')['train_length_limit']
    train_x,train_lengths,train_encoding = encode_events(training['events'],vocabulary,maximum)
    val_x,val_lengths,val_encoding = encode_events(validation['events'],vocabulary,maximum)
    model = LogGRU(len(vocabulary)+2)
    print(model,'\nTrainable parameters:',sum(p.numel() for p in model.parameters()),flush=True)
    history,summary = fit_network(model,train_x,train_lengths,training['y'].to_numpy(dtype='int64'),
                                   val_x,val_lengths,validation['y'].to_numpy(dtype='int64'),DATA / 'prepared/hdfs_gru.pt')
    scores = network_scores(model,val_x,val_lengths)
    threshold = threshold_max_f1(validation['y'],scores)
    torch.save(dict(state_dict=model.state_dict(),vocabulary=vocabulary,maximum_length=maximum,
                    threshold=threshold,seed=config['seed'],label_one='anomaly',architecture='LogGRU'), MODELS / 'hdfs_gru.pt')
    summary.update(maximum_length=maximum,vocabulary_size=len(vocabulary)+2,threshold=threshold,
                    validation_metrics=metrics(validation['y'],scores,threshold),train_encoding=train_encoding,
                    validation_encoding=val_encoding,model_sha256=digest(MODELS / 'hdfs_gru.pt'))
    learning_plot(history,FIGURES / 'hdfs_learning_curves.png','Packed GRU, seed 42')
    write_json(RESULTS / 'hdfs_gru.json',summary)
    return summary


def evaluate_logs():
    config = configure()
    if (RESULTS / 'hdfs_test.json').exists():
        saved=read_json(RESULTS / 'hdfs_test.json')
        if saved['model_hashes'] != {name:digest(MODELS/name) for name in ('hdfs_gru.pt','hdfs_counts.joblib')}:
            raise ValueError('Models changed after the frozen HDFS Test evaluation.')
        return pd.read_csv(RESULTS/'hdfs_test_metrics.csv')
    train_logs();parts=load_parts();test=parts['test']
    checkpoint=torch.load(MODELS/'hdfs_gru.pt',map_location='cpu',weights_only=True)
    model=LogGRU(len(checkpoint['vocabulary'])+2);model.load_state_dict(checkpoint['state_dict'])
    matrix,lengths,encoding=encode_events(test['events'],checkpoint['vocabulary'],checkpoint['maximum_length'])
    baseline=joblib.load(MODELS/'hdfs_counts.joblib')
    counts=event_counts(test['events'],baseline['vocabulary'])
    scores={'Event counts + LR':baseline['model'].predict_proba(counts)[:,1],
            'GRU':network_scores(model,matrix,lengths)}
    thresholds={'Event counts + LR':baseline['threshold'],'GRU':checkpoint['threshold']}
    unseen=~test['seen_in_train'].to_numpy(dtype=bool)
    rows=[]
    for name,values in scores.items():
        for subset,mask in [('all',np.ones(len(test),dtype=bool)),('unseen',unseen)]:
            result=metrics(test.loc[mask,'y'],values[mask],thresholds[name]);result.update(model=name,subset=subset);rows.append(result)
    table=pd.DataFrame(rows);table.to_csv(RESULTS/'hdfs_test_metrics.csv',index=False)
    rng=np.random.default_rng(config['seed'])
    shuffled=[];prefix_shuffled=[]
    for sequence in test['events']:
        events=parse_events(sequence)
        shuffled.append(' '.join(rng.permutation(events)))
        prefix=events[:checkpoint['maximum_length']]
        prefix_shuffled.append(' '.join(list(rng.permutation(prefix))+events[len(prefix):]))
    assert np.array_equal(counts,event_counts(shuffled,baseline['vocabulary']))
    assert np.array_equal(counts,event_counts(prefix_shuffled,baseline['vocabulary']))
    order=[]
    original_metrics=metrics(test['y'],scores['GRU'],checkpoint['threshold'])
    for name,sequences in [('original',test['events']),('full_sequence_shuffle',shuffled),('retained_prefix_shuffle',prefix_shuffled)]:
        if name=='original':values=scores['GRU']
        else:
            encoded,shuffled_lengths,_=encode_events(sequences,checkpoint['vocabulary'],checkpoint['maximum_length'])
            values=network_scores(model,encoded,shuffled_lengths)
        result=metrics(test['y'],values,checkpoint['threshold'])
        result.update(order=name,delta_pr_auc=result['pr_auc']-original_metrics['pr_auc'])
        order.append(result)
    pd.DataFrame(order).to_csv(RESULTS/'hdfs_order_test.csv',index=False)
    np.savez_compressed(RESULTS/'hdfs_test_predictions.npz',labels=test['y'].to_numpy(dtype='int64'),
                        gru=scores['GRU'],baseline=scores['Event counts + LR'],unseen=unseen)
    cases=test.copy();cases['score']=scores['GRU'];cases['alert']=scores['GRU']>=checkpoint['threshold'];cases['model']='GRU'
    detected_pool=cases.loc[cases['y'].eq(1)&cases['alert']].sort_values('score',ascending=False)
    detected=detected_pool.drop_duplicates('events').head(2)
    if len(detected)<2:
        extra=detected_pool.loc[~detected_pool['BlockId'].isin(detected['BlockId'])].head(2-len(detected))
        detected=pd.concat([detected,extra])
    missed=cases.loc[cases['y'].eq(1)&~cases['alert']].sort_values('score').head(1)
    note=f'{len(detected)} detected and {len(missed)} missed GRU anomalies; distinct detected traces are preferred.'
    if missed.empty:
        candidates=test.copy();candidates['score']=scores['Event counts + LR'];candidates['alert']=candidates['score']>=baseline['threshold'];candidates['model']='Event counts + LR'
        missed=candidates.loc[candidates['y'].eq(1)&~candidates['alert']].sort_values('score').head(1)
        if missed.empty:
            note=f'{len(detected)} detected GRU examples. Neither model has a false negative on this Test split, so no missed anomaly can be shown.'
        else:
            note=f'{len(detected)} detected GRU examples. No GRU false negatives on this Test split; the missed example is explicitly from the count baseline.'
    chosen=pd.concat([detected,missed],ignore_index=True)
    chosen['case']=['detected_'+str(i+1) for i in range(len(detected))]+['missed' for _ in range(len(missed))]
    chosen.to_csv(RESULTS/'hdfs_error_cases.csv',index=False)
    templates=pd.read_csv(DATA/'raw/hdfs/HDFS.log_templates.csv',dtype=str,keep_default_na=False)
    mapping={parse_events(row['EventId'])[0]:row['EventTemplate'] for _,row in templates.iterrows()}
    rendered=[]
    for _,row in chosen.iterrows():
        for step,event in enumerate(parse_events(row['events']),1):
            rendered.append(dict(case=row['case'],BlockId=row['BlockId'],model=row['model'],step=step,event=event,
                                 template=mapping.get(event,'[Unknown event template]')))
    pd.DataFrame(rendered).to_csv(RESULTS/'hdfs_case_templates.csv',index=False)
    sample=test.iloc[np.random.default_rng(config['seed']).choice(len(test),20,replace=False)]
    sample[['BlockId','events']].to_csv(ROOT/'examples/hdfs_20.csv',index=False)
    write_json(RESULTS/'hdfs_test.json',dict(encoding=encoding,seen=int((~unseen).sum()),unseen=int(unseen.sum()),
                 error_case_note=note,model_hashes={name:digest(MODELS/name) for name in ('hdfs_gru.pt','hdfs_counts.joblib')},
                 order_test_note='Full shuffle can change the retained prefix for long traces. The prefix-only control preserves the GRU input multiset.'))
    return table
