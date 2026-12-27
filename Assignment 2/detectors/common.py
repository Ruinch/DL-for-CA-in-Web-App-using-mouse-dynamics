"""Shared experiment settings, metrics and deterministic training utilities."""

import base64
import hashlib
import json
import os
from pathlib import Path
import random
import re
from tempfile import gettempdir

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, auc)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
MODELS = ROOT / 'models'
FIGURES = Path(gettempdir()) / 'dlc-a2-plots' / hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]


def settings():
    return json.loads((ROOT / 'settings.json').read_text(encoding='utf-8'))


def configure():
    config = settings()
    os.environ.setdefault('OMP_NUM_THREADS', str(config['cpu_threads']))
    os.environ.setdefault('MKL_NUM_THREADS', str(config['cpu_threads']))
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'data' / 'matplotlib'))
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.set_num_threads(config['cpu_threads'])
    torch.use_deterministic_algorithms(True)
    for directory in (DATA, RESULTS, MODELS, FIGURES, ROOT / 'examples'):
        directory.mkdir(parents=True, exist_ok=True)
    restore_notebook_figures()
    return config


def restore_notebook_figures():
    """Restore recorded plots to the temporary folder for cached notebook reruns."""
    sources = {
        '01_urls_baseline.ipynb': ['url_class_comparison.png'],
        '02_char_cnn.ipynb': ['url_learning_curves.png', 'url_confusion_matrix.png'],
        '04_hdfs_rnn.ipynb': ['hdfs_learning_curves.png'],
    }
    for notebook, names in sources.items():
        missing = [name for name in names if not (FIGURES / name).is_file()]
        path = ROOT / 'notebooks' / notebook
        if not missing or not path.is_file():
            continue
        cells = json.loads(path.read_text(encoding='utf-8'))['cells']
        for name in missing:
            for cell in cells:
                source = cell.get('source', '')
                source = ''.join(source) if isinstance(source, list) else source
                if name not in source:
                    continue
                for output in cell.get('outputs', []):
                    encoded = output.get('data', {}).get('image/png')
                    if encoded:
                        encoded = ''.join(encoded) if isinstance(encoded, list) else encoded
                        (FIGURES / name).write_bytes(base64.b64decode(encoded))
                        break
                if (FIGURES / name).is_file():
                    break


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def threshold_max_f1(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if not len(thresholds):
        raise ValueError('Threshold selection requires nonempty validation predictions.')
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros(len(thresholds)), where=(precision[:-1] + recall[:-1]) > 0)
    # The highest threshold wins an exact tie. Test labels never enter this function.
    best = np.flatnonzero(f1 == np.max(f1))[-1]
    return float(thresholds[best])


def metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if not len(labels):
        return dict(rows=0, positives=0, prevalence=None, pr_auc=None, average_precision=None, pr_auc_trapezoid=None,
                    f1=None, precision=None, recall=None, fpr=None, tn=0, fp=0, fn=0, tp=0, threshold=float(threshold))
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Scores must be finite values between zero and one.')
    decisions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
    precision_curve, recall_curve, _ = precision_recall_curve(labels, scores)
    positive = int(labels.sum())
    return dict(rows=len(labels), positives=positive, prevalence=float(labels.mean()),
                pr_auc=float(auc(recall_curve, precision_curve)) if positive else None,
                average_precision=float(average_precision_score(labels, scores)) if positive else None,
                pr_auc_trapezoid=float(auc(recall_curve, precision_curve)) if positive else None,
                f1=float(f1_score(labels, decisions, zero_division=0)),
                precision=float(precision_score(labels, decisions, zero_division=0)) if np.any(decisions) else None,
                recall=float(recall_score(labels, decisions, zero_division=0)) if positive else None,
                fpr=float(fp / (fp + tn)) if fp + tn else None,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), threshold=float(threshold))


def normalized_url(value):
    value = str(value).strip().lower()
    value = re.sub(r'^https?://', '', value)
    value = re.sub(r'^www\.', '', value)
    return value[:-1] if value.endswith('/') else value


def learning_plot(history, destination, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.1))
    axes[0].plot(history['epoch'], history['train_loss'], color='black', marker='o', markersize=3)
    axes[0].set(xlabel='Epoch', ylabel='Weighted training loss')
    axes[1].plot(history['epoch'], history['validation_pr_auc'], color='black', marker='o', markersize=3)
    axes[1].set(xlabel='Epoch', ylabel='Validation PR-AUC (trapezoidal)')
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(destination, dpi=170, bbox_inches='tight')
    plt.close(figure)


def fit_network(model, train_x, train_lengths, train_y, val_x, val_lengths, val_y, output):
    """Train one seed, restore the best validation PR-AUC checkpoint, and return its history."""
    import time
    import pandas as pd
    from torch.utils.data import TensorDataset, DataLoader
    config = settings()
    weights = float(np.sum(train_y == 0) / np.sum(train_y == 1))
    loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights))
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    dataset = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_lengths),
                            torch.from_numpy(train_y.astype('float32')))
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(config['seed']))
    best_ap, best_epoch, stale = -1.0, 0, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, config['max_epochs'] + 1):
        model.train()
        total = 0.0
        for features, lengths, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features, lengths), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total += float(loss.detach()) * len(targets)
        scores = network_scores(model, val_x, val_lengths)
        validation_ap = float(average_precision_score(val_y, scores))
        p, r, _ = precision_recall_curve(val_y, scores)
        validation_pr_auc = float(auc(r, p))
        history.append(dict(epoch=epoch, train_loss=total / len(train_y), validation_ap=validation_ap, validation_pr_auc=validation_pr_auc))
        pd.DataFrame(history).to_csv(RESULTS / f'{output.stem}_history.csv', index=False)
        print(f'{output.stem} epoch={epoch} loss={total / len(train_y):.6f} validation_PR_AUC={validation_pr_auc:.6f}', flush=True)
        if validation_pr_auc > best_ap:
            best_ap, best_epoch, stale = validation_pr_auc, epoch, 0
            torch.save(model.state_dict(), output)
        else:
            stale += 1
        if stale >= config['patience']:
            break
    model.load_state_dict(torch.load(output, map_location='cpu', weights_only=True))
    return pd.DataFrame(history), dict(best_epoch=best_epoch, epochs=len(history), best_validation_pr_auc=best_ap,
                                     positive_weight=weights, train_seconds=time.perf_counter() - started,
                                     parameters=sum(p.numel() for p in model.parameters()))


def network_scores(model, matrix, lengths, batch_size=1024):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(matrix), batch_size):
            features = torch.from_numpy(matrix[start:start + batch_size])
            size = torch.from_numpy(lengths[start:start + batch_size])
            chunks.append(torch.sigmoid(model(features, size)).numpy())
    return np.concatenate(chunks) if chunks else np.empty(0, dtype='float32')
