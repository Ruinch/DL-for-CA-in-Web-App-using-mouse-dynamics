"""Check split integrity, padding, thresholds and saved-model inference."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from .common import ROOT, DATA, RESULTS, MODELS, configure, read_json, digest, threshold_max_f1
from .urls import CharCNN, encode_urls
from .logs import LogGRU, parse_events, encode_events, event_counts
from .inference import score_frame


def check(require_hdfs=True):
    configure()
    checks = []
    labels = np.array([0, 1, 1, 0, 1])
    scores = np.array([.1, .4, .4, .8, .9])
    threshold = threshold_max_f1(labels, scores)
    assert f1_score(labels, scores >= threshold) == max(f1_score(labels, scores >= t) for t in np.unique(scores))
    checks.append('Maximum-F1 threshold matches exhaustive validation candidates.')

    checkpoint = torch.load(MODELS / 'url_cnn.pt', map_location='cpu', weights_only=True)
    cnn = CharCNN(len(checkpoint['vocabulary']) + 2).eval()
    cnn.load_state_dict(checkpoint['state_dict'])
    tokens = torch.tensor([[2, 3, 4, 5, 6, 0, 0], [2, 3, 0, 0, 0, 0, 0]])
    lengths = torch.tensor([5, 2])
    with torch.no_grad():
        assert torch.allclose(cnn(tokens, lengths), cnn(torch.nn.functional.pad(tokens, (0, 12)), lengths), atol=1e-6)
    _, _, unknown = encode_urls(['https://www.cаmpus.invalid/'], checkpoint['vocabulary'], 75)
    assert unknown['unknown_characters'] >= 1
    checks.append('CNN ignores added padding; an unseen Cyrillic character maps to UNK.')

    source = ROOT / 'redteam_urls.csv'
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    result = score_frame(frame)
    pd.testing.assert_frame_equal(result[frame.columns], frame)
    assert result['score'].between(0, 1).all() and result['alert'].isin([0, 1]).all()
    saved = pd.read_csv(RESULTS / 'redteam_scored.csv')
    np.testing.assert_allclose(result['score'], saved['score'], atol=1e-7)
    assert result['alert'].tolist() == saved['alert'].tolist()
    expected=frame['intent'].map({'phishing':1,'legitimate':0}).to_numpy()
    assert np.all(result['alert'].to_numpy()!=expected)
    for invalid in (pd.DataFrame({'other':['x']}), pd.DataFrame({'url':['x'],'events':['E1']}), pd.DataFrame({'url':['']})):
        try:
            score_frame(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('An invalid inference input was accepted.')
    checks.append('URL inference preserves input, replays saved predictions and rejects invalid schemas.')

    if (DATA / 'prepared/urls.csv').exists():
        data = pd.read_csv(DATA / 'prepared/urls.csv', keep_default_na=False)
        assert data.groupby('Domain')['split'].nunique().max() == 1
        assert data.groupby('URL')['split'].nunique().max() == 1
        expected_vocabulary = set(''.join(data.loc[data['split'].eq('train'), 'URL']))
        assert set(checkpoint['vocabulary']) == expected_vocabulary
        checks.append('URL domains and identical URLs are split-disjoint; vocabulary is Train-only.')
    assert digest(MODELS / 'url_cnn.pt') == read_json(RESULTS / 'url_cnn.json')['model_sha256']

    sequences = ['E1 E2 E1 E3', 'E3 E99']
    vocabulary = {'E1':2, 'E2':3, 'E3':4}
    assert np.array_equal(event_counts(sequences, vocabulary), event_counts(['E3 E1 E2 E1', 'E99 E3'], vocabulary))
    assert parse_events('[1, 2, 1]') == ['E1', 'E2', 'E1']
    _, _, unknown = encode_events(sequences, vocabulary, 4)
    assert unknown['unknown_events'] == 1
    gru = LogGRU(5).eval()
    with torch.no_grad():
        assert torch.allclose(gru(tokens.clamp(max=4), lengths),
                              gru(torch.nn.functional.pad(tokens.clamp(max=4), (0, 5), value=4), lengths), atol=1e-6)
    checks.append('GRU packing ignores tail padding; event-count and UNK invariants hold.')
    if require_hdfs:
        assert (MODELS / 'hdfs_gru.pt').is_file() and (MODELS / 'hdfs_counts.joblib').is_file()
        sample = pd.read_csv(ROOT / 'examples/hdfs_20.csv', dtype=str, keep_default_na=False)
        scored = score_frame(sample)
        pd.testing.assert_frame_equal(sample, scored[sample.columns])
        saved = pd.read_csv(RESULTS / 'hdfs_20_scored.csv')
        np.testing.assert_allclose(scored['score'], saved['score'], atol=1e-7)
        assert scored['alert'].tolist() == saved['alert'].tolist()
        assert len(sample) == 20
        assert not any(read_json(RESULTS / 'hdfs_audit.json')['block_overlap'].values())
        checkpoint=torch.load(MODELS/'hdfs_gru.pt',map_location='cpu',weights_only=True)
        if (DATA/'prepared/hdfs.csv').exists():
            blocks=pd.read_csv(DATA/'prepared/hdfs.csv',keep_default_na=False)
            assert blocks.groupby('BlockId')['split'].nunique().max()==1
            training=set(blocks.loc[blocks['split'].eq('train'),'events'])
            test=blocks.loc[blocks['split'].eq('test')]
            assert np.array_equal(test['seen_in_train'].to_numpy(dtype=bool),test['events'].isin(training).to_numpy())
            assert set(checkpoint['vocabulary'])=={event for sequence in training for event in sequence.split()}
            assert len(blocks)==150000
            checks.append('HDFS 150,000-block sample, full-sequence seen flags and Train-only event vocabulary agree with source splits.')
        checks.append('HDFS saved inference replays all 20 handover rows; BlockId split overlap is zero.')
    model_bytes = sum(path.stat().st_size for path in MODELS.iterdir() if path.is_file())
    assert model_bytes < 50_000_000
    for message in checks:
        print('PASS:', message)
    print('Model artifacts:', model_bytes, 'bytes; less than 50 MB.')
    return checks
