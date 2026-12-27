"""Domain-disjoint URL preparation, TF-IDF baseline and character CNN."""

import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from .common import (DATA, RESULTS, MODELS, FIGURES, configure, settings, read_json,
                     write_json, digest, metrics, threshold_max_f1, normalized_url,
                     fit_network, network_scores, learning_plot)


class CharCNN(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=5, padding=2)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(128, 1)

    def forward(self, tokens, lengths):
        features = torch.relu(self.conv(self.embedding(tokens).transpose(1, 2)))
        valid = torch.arange(tokens.shape[1], device=tokens.device)[None, :] < lengths[:, None]
        features = features.masked_fill(~valid[:, None, :], float('-inf'))
        pooled = features.amax(dim=2)
        return self.output(self.dropout(pooled)).squeeze(-1)


def encode_urls(urls, vocabulary, maximum):
    matrix = np.zeros((len(urls), maximum), dtype='int64')
    lengths = np.empty(len(urls), dtype='int64')
    unknown = total = truncated = 0
    for row, value in enumerate(urls):
        value = str(value).strip()
        if not value:
            raise ValueError(f'Empty URL at row {row}.')
        truncated += len(value) > maximum
        characters = value[:maximum]
        indices = [vocabulary.get(character, 1) for character in characters]
        unknown += indices.count(1)
        total += len(indices)
        matrix[row, :len(indices)] = indices
        lengths[row] = len(indices)
    return matrix, lengths, dict(rows=len(urls), truncated=int(truncated), unknown_characters=unknown,
                                encoded_characters=total, unknown_share=unknown / total if total else 0.0)


def load_parts():
    frame = pd.read_csv(DATA / 'prepared/urls.csv', keep_default_na=False)
    return {name: frame.loc[frame['split'].eq(name)].reset_index(drop=True)
            for name in ('train', 'validation', 'test')}


def prepare_urls():
    config = configure()
    destination = DATA / 'prepared/urls.csv'
    if destination.exists() and (RESULTS / 'url_audit.json').exists():
        return read_json(RESULTS / 'url_audit.json')
    source = DATA / 'raw/PhiUSIIL_Phishing_URL_Dataset.csv'
    frame = pd.read_csv(source, usecols=['URL', 'Domain', 'label'], dtype=str, keep_default_na=False)
    original_rows = len(frame)
    frame['URL'] = frame['URL'].str.strip()
    frame['Domain'] = frame['Domain'].str.strip().str.lower().str.rstrip('.')
    if not frame['label'].isin(['0', '1']).all() or frame[['URL', 'Domain']].eq('').any().any():
        raise ValueError('Missing URL/domain or invalid source labels.')
    frame['y'] = 1 - frame['label'].astype('int64')
    frame['row_id'] = np.arange(len(frame))
    frame['length'] = frame['URL'].str.len()
    groups = frame['Domain'].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=config['seed'])
    train, holdout = next(splitter.split(frame, frame['y'], groups))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=config['seed'])
    validation, test = next(splitter.split(frame.iloc[holdout], frame.iloc[holdout]['y'], groups[holdout]))
    indices = {'train': train, 'validation': holdout[validation], 'test': holdout[test]}
    frame['split'] = ''
    group_sets = {}
    split_rows = []
    for name, selected in indices.items():
        frame.loc[selected, 'split'] = name
        group_sets[name] = set(frame.iloc[selected]['Domain'])
        split_rows.append(dict(split=name, rows=len(selected), domains=len(group_sets[name]),
                               phishing=int(frame.iloc[selected]['y'].sum()),
                               phishing_share=float(frame.iloc[selected]['y'].mean())))
    overlaps = {f'{a}/{b}': len(group_sets[a] & group_sets[b])
                for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]}
    assert not any(overlaps.values()) and frame['split'].ne('').all()
    comparison = []
    for label, part in frame.groupby('y'):
        text = part['URL'].str.lower()
        comparison.append(dict(label='phishing' if label else 'legitimate', y=int(label), rows=len(part),
                               share=len(part) / len(frame), mean_length=float(part['length'].mean()),
                               median_length=float(part['length'].median()), p95_length=float(part['length'].quantile(.95)),
                               maximum_length=int(part['length'].max()),
                               https_share=float(text.str.startswith('https://').mean()),
                               www_share=float(text.str.contains('www.', regex=False).mean())))
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame[['row_id', 'URL', 'Domain', 'y', 'split']].to_csv(destination, index=False)
    pd.DataFrame(split_rows).to_csv(RESULTS / 'url_splits.csv', index=False)
    pd.DataFrame(comparison).to_csv(RESULTS / 'url_class_comparison.csv', index=False)
    frame[['row_id', 'Domain', 'y', 'split']].to_csv(DATA / 'prepared/url_split_manifest.csv.gz', index=False)
    train_lengths = frame.loc[frame['split'].eq('train'), 'length']
    audit = dict(rows=original_rows, phishing=int(frame['y'].sum()), legitimate=int((frame['y'] == 0).sum()),
                 unique_domains=int(frame['Domain'].nunique()), exact_duplicate_urls=int(frame['URL'].duplicated().sum()),
                 label_mapping='1 - original_label; phishing=1; legitimate=0',
                 domain_normalization='strip surrounding whitespace, lowercase, remove trailing domain dot',
                 domain_overlap=overlaps, maximum_length=max(5, int(np.ceil(train_lengths.quantile(config['length_quantile'])))),
                 source_sha256=digest(source), split_manifest_sha256=digest(DATA / 'prepared/url_split_manifest.csv.gz'))
    write_json(RESULTS / 'url_audit.json', audit)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    cap = int(np.ceil(frame['length'].quantile(.995)))
    bins = np.linspace(0, cap, 45)
    for label, color in [(0, 'black'), (1, 'gray')]:
        values = frame.loc[frame['y'].eq(label), 'length'].clip(upper=cap)
        axes[0].hist(values, bins=bins, histtype='step', color=color,
                     label='phishing' if label else 'legitimate', linewidth=1.5, density=True)
    axes[0].set(xlabel=f'URL length (last bin includes lengths >= {cap})', ylabel='Density')
    axes[0].axvline(audit['maximum_length'], color='black', linestyle=':', label='Train 95th percentile')
    axes[0].legend(fontsize=8)
    table = pd.DataFrame(comparison).set_index('label')
    x = np.arange(2)
    for offset, name, color in [(-.18, 'legitimate', 'white'), (.18, 'phishing', 'gray')]:
        axes[1].bar(x + offset, table.loc[name, ['https_share', 'www_share']].astype(float),
                    width=.36, label=name, color=color, edgecolor='black')
    axes[1].set(xticks=x, xticklabels=['Starts with https://', 'Contains www.'], ylabel='Share', ylim=(0, 1.05))
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES / 'url_class_comparison.png', dpi=170, bbox_inches='tight')
    plt.close(figure)
    return audit


def train_baseline():
    config = configure()
    if (RESULTS / 'url_baseline.json').exists():
        return read_json(RESULTS / 'url_baseline.json')
    prepare_urls()
    parts = load_parts()
    training, validation = parts['train'], parts['validation']
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), lowercase=False,
                                 min_df=1, max_features=config['tfidf_max_features'], dtype=np.float32,
                                 sublinear_tf=True)
    train_x = vectorizer.fit_transform(training['URL'])
    validation_x = vectorizer.transform(validation['URL'])
    candidates, models = [], []
    with threadpool_limits(limits=config['cpu_threads']):
        for value in (.1, 1., 10.):
            model = LogisticRegression(C=value, class_weight='balanced', solver='liblinear',
                                       max_iter=1000, random_state=config['seed'])
            started = time.perf_counter()
            model.fit(train_x, training['y'])
            scores = model.predict_proba(validation_x)[:, 1]
            result = metrics(validation['y'], scores, .5)
            candidates.append(dict(C=value, validation_pr_auc=result['pr_auc'],
                                   validation_ap=result['average_precision'], fit_seconds=time.perf_counter() - started,
                                   iterations=int(model.n_iter_.max())))
            models.append(model)
            print('URL baseline', candidates[-1], flush=True)
    selected = int(np.argmax([row['validation_pr_auc'] for row in candidates]))
    model = models[selected]
    validation_scores = model.predict_proba(validation_x)[:, 1]
    threshold = threshold_max_f1(validation['y'], validation_scores)
    pd.DataFrame(candidates).to_csv(RESULTS / 'url_baseline_tuning.csv', index=False)
    joblib.dump(dict(vectorizer=vectorizer, model=model, threshold=threshold, seed=config['seed'],
                     label_one='phishing', input='raw URL after stripping surrounding whitespace'),
                MODELS / 'url_tfidf.joblib', compress=3)
    normalized_vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), lowercase=False,
                                            min_df=1, max_features=config['tfidf_max_features'],
                                            dtype=np.float32, sublinear_tf=True)
    normalized_train = normalized_vectorizer.fit_transform(training['URL'].map(normalized_url))
    normalized_validation = normalized_vectorizer.transform(validation['URL'].map(normalized_url))
    normalized_model = LogisticRegression(C=candidates[selected]['C'], class_weight='balanced',
                                          solver='liblinear', max_iter=1000, random_state=config['seed'])
    with threadpool_limits(limits=config['cpu_threads']):
        normalized_model.fit(normalized_train, training['y'])
        normalized_scores = normalized_model.predict_proba(normalized_validation)[:, 1]
    normalized_result = metrics(validation['y'], normalized_scores, .5)
    summary = dict(selected_C=candidates[selected]['C'], threshold=threshold,
                   validation_pr_auc=candidates[selected]['validation_pr_auc'],
                   normalized_validation_pr_auc=normalized_result['pr_auc'],
                   normalized_validation_ap=normalized_result['average_precision'],
                   format_check_C='Selected raw-baseline C reused; no second hyperparameter search',
                   vocabulary_size=len(vectorizer.vocabulary_), model_sha256=digest(MODELS / 'url_tfidf.joblib'))
    write_json(RESULTS / 'url_baseline.json', summary)
    return summary


def train_cnn():
    config = configure()
    if (RESULTS / 'url_cnn.json').exists():
        return read_json(RESULTS / 'url_cnn.json')
    train_baseline()
    parts = load_parts()
    training, validation = parts['train'], parts['validation']
    vocabulary = {character: index + 2 for index, character in enumerate(sorted(set(''.join(training['URL']))))}
    maximum = read_json(RESULTS / 'url_audit.json')['maximum_length']
    train_x, train_lengths, train_encoding = encode_urls(training['URL'], vocabulary, maximum)
    val_x, val_lengths, val_encoding = encode_urls(validation['URL'], vocabulary, maximum)
    model = CharCNN(len(vocabulary) + 2)
    print(model, '\nTrainable parameters:', sum(p.numel() for p in model.parameters()), flush=True)
    history, summary = fit_network(model, train_x, train_lengths, training['y'].to_numpy(dtype='int64'),
                                    val_x, val_lengths, validation['y'].to_numpy(dtype='int64'),
                                    DATA / 'prepared/url_cnn.pt')
    scores = network_scores(model, val_x, val_lengths)
    threshold = threshold_max_f1(validation['y'], scores)
    checkpoint = dict(state_dict=model.state_dict(), vocabulary=vocabulary, maximum_length=maximum,
                       threshold=threshold, seed=config['seed'], label_one='phishing', architecture='CharCNN')
    torch.save(checkpoint, MODELS / 'url_cnn.pt')
    summary.update(maximum_length=maximum, vocabulary_size=len(vocabulary) + 2, threshold=threshold,
                    validation_metrics=metrics(validation['y'], scores, threshold),
                    train_encoding=train_encoding, validation_encoding=val_encoding,
                    model_sha256=digest(MODELS / 'url_cnn.pt'))
    learning_plot(history, FIGURES / 'url_learning_curves.png', 'Character CNN, seed 42')
    write_json(RESULTS / 'url_cnn.json', summary)
    return summary


def evaluate_urls():
    configure()
    if (RESULTS / 'url_test.json').exists():
        saved = read_json(RESULTS / 'url_test.json')
        if saved['model_hashes'] != {name: digest(MODELS / name) for name in ('url_cnn.pt', 'url_tfidf.joblib')}:
            raise ValueError('Models changed after the frozen Test evaluation. Start a new experiment directory.')
        return pd.read_csv(RESULTS / 'url_test_metrics.csv')
    train_cnn()
    test = load_parts()['test']
    baseline = joblib.load(MODELS / 'url_tfidf.joblib')
    checkpoint = torch.load(MODELS / 'url_cnn.pt', map_location='cpu', weights_only=True)
    model = CharCNN(len(checkpoint['vocabulary']) + 2)
    model.load_state_dict(checkpoint['state_dict'])
    matrix, lengths, encoding = encode_urls(test['URL'], checkpoint['vocabulary'], checkpoint['maximum_length'])
    scores = {'TF-IDF + LR': baseline['model'].predict_proba(baseline['vectorizer'].transform(test['URL']))[:, 1],
              'Char CNN': network_scores(model, matrix, lengths)}
    thresholds = {'TF-IDF + LR': baseline['threshold'], 'Char CNN': checkpoint['threshold']}
    rows = []
    for name, values in scores.items():
        row = metrics(test['y'], values, thresholds[name]);row['model'] = name;rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / 'url_test_metrics.csv', index=False)
    np.savez_compressed(RESULTS / 'url_test_predictions.npz', labels=test['y'].to_numpy(dtype='int64'),
                        cnn=scores['Char CNN'], baseline=scores['TF-IDF + LR'])
    write_json(RESULTS / 'url_test.json', dict(encoding=encoding, test_rows=len(test),
                model_hashes={name: digest(MODELS / name) for name in ('url_cnn.pt', 'url_tfidf.joblib')}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    figure, axis = plt.subplots(figsize=(4.2, 3.5))
    ConfusionMatrixDisplay.from_predictions(test['y'], scores['Char CNN'] >= thresholds['Char CNN'],
                                           labels=[0, 1], display_labels=['Legitimate', 'Phishing'],
                                           cmap='Greys', colorbar=False, ax=axis)
    axis.set_title('CNN Test decisions at the Validation threshold')
    figure.tight_layout();figure.savefig(FIGURES / 'url_confusion_matrix.png', dpi=170, bbox_inches='tight');plt.close(figure)
    return table
