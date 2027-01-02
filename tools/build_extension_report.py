"""Render a concise English research record from actual extension CSVs."""
from pathlib import Path
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def table(frame,columns):
    def value(v):
        if isinstance(v,float):return '' if pd.isna(v) else f'{v:.5f}'
        return str(v)
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+
                     ['| '+' | '.join(value(row[c]) for c in columns)+' |' for _,row in frame.iterrows()])


def main():
    out=ROOT/'results/extension_v1';comparison=pd.read_csv(out/'model_comparison.csv',float_precision='round_trip')
    bootstrap=pd.read_csv(out/'paired_session_bootstrap_differences.csv',float_precision='round_trip')
    policies=pd.read_csv(out/'policy_v2/policy_comparison.csv',float_precision='round_trip')
    text='''# Research extension: measured findings

Team: Ramazan Ersainov and Mansur Rashid. Date: 29 December 2026.

We added a temporal CNN, MC Dropout, an externally validation-stopped MLP and a local model demonstration to the existing project. Real training and classification results use the frozen Balabit cohort. The original Midterm submission and scientific outputs remain unchanged. This document supplements the Midterm; it does not replace its five-page report.

## Data and experimental scope

The experiment uses 65 known-owner Balabit source sessions, 2,253,816 raw events and 17,438 non-overlapping 128-event windows. Each physical window produces one genuine and one simulated different-account claim. Entire source sessions, including both claims, stay together: 45 train, 10 validation and 10 test sessions. All ten accounts are represented in each partition. Class 1 means impostor; AP means average precision. The balanced simulated claim distribution does not estimate natural deployment prevalence.

The original test was already visible at Midterm. This continuation is exploratory, with validation-only checkpoint/calibration choices, rather than a new independent confirmatory holdout. Official challenge test recordings and public labels remain unused. Browser automation is excluded from the research dataset.

## Models and thresholded results

The original Logistic Regression/MLP artifacts are reused. The new 64/32 MLP checkpoints on external validation log-loss (up to 300 epochs, patience 20). The CNN has five sequence channels, convolution widths 16/32, kernels 7/5, dropout 0.2 and a 16-unit head. It checkpoints on external validation BCE (up to 40 epochs, patience 7). Channel statistics use unique training source windows only. MC uses 20 dropout passes with the same saved CNN weights.

At the pooled maximum-validation-F1 threshold:

'''
    text+=table(comparison.loc[comparison.operating_point=='validation_f1'],['model','pr_auc_ap','f1','precision','recall','fpr'])
    text+='''

The MC CNN has the highest pooled AP in this run, but it does not lead all thresholded metrics. In particular, the deterministic CNN has higher genuine-window FPR than the original baselines at this F1 operating point. We therefore also report a different operating point: per-account thresholds with empirical validation genuine-window FPR at most 5%. These thresholds are not refitted on test:

'''
    text+=table(comparison.loc[comparison.operating_point=='per_account_fpr05'],['model','pr_auc_ap','f1','precision','recall','fpr'])
    text+='''

Actual test FPR can exceed the 5% validation target substantially. This is a measured calibration-transfer limitation, not a guaranteed false-alarm bound. Per-account and macro tables, diagnostics and complete predictions remain available in the result directory.

## Sampling uncertainty and computation

Paired AP differences use 300 bootstrap replicates of whole test source sessions, preserving all windows and both claims, with the same resamples across models:

'''
    text+=table(bootstrap,['model_a','model_b','ap_difference_a_minus_b','lower_95','upper_95'])
    text+='''

Every listed difference interval includes zero. We do not claim an established improvement on this small cohort. Bootstrap intervals do not address test reuse, other datasets or unseen users.

The additional MLP took 6.997 seconds and all ten CNN account models took 82.056 seconds on the recorded CPU run. The same CNN training cost must not be counted twice. Deterministic CNN scoring took 0.03764 seconds per 1,000 claim windows and MC took 0.87405 seconds (about 23.2 times as much). These are single full-batch scoring measurements without raw feature extraction, HTTP or event waiting. They are not online detection latency or a controlled comparison with the historical Midterm timing procedure.

## Continuous authentication policies

We use validation-derived per-account score thresholds, three confident mismatch observations and a latched reauthentication state. Uncertain evidence pauses the confident mismatch streak. MC uncertainty above the genuine-validation 90th percentile requests more data, bounded by three uncertain windows or 30 observed seconds after the first uncertain decision. Missing activity does not grant a new Allow.

A timer bug was corrected after the initial replay: v1 began the uncertainty period at the start of an already completed window; v2 starts when its uncertain decision becomes known. Both result versions are retained. No checkpoint, calibration threshold or split changed. The operational default uses validation replay outcomes and a deterministic tie preference. That application-selection rule was added during development and is exploratory.

For each model/partition we use ten genuine episodes, ten other-user claims and ten constructed handovers. The handover concatenates ten genuine and twenty other-user windows, keeping the claim constant and the source partition fixed. One source session per owner and one cyclic impostor pairing are used. These are not actual observed handovers or independent participants. A request before the splice is premature and cannot count as successful detection.

Corrected policy v2 test outcomes:

'''
    text+=table(policies.loc[policies.partition=='test'],['model','genuine_episodes','false_request_episode_rate','spliced_takeovers','takeover_detection_rate','premature_request_rate','median_detected_delay_windows'])
    text+='''

MC causes 3/10 genuine episodes to request reauthentication, compared with 1/10 for deterministic CNN. Both detect 9/10 splices, while 1/10 splice episodes is prematurely interrupted. The median of three windows is conditional on detections. Replay seconds sum within-window recorded duration and remove gaps; they are not natural browser wall-clock delay.

The current uncertainty-aware policy does not support our convenience hypothesis. The next experiment needs a separately locked browser evaluation before any new policy claim. We retain these negative outcomes instead of tuning to the observed test failures.

## Application and next study

The local FastAPI application serves the existing collector with actual reference-model inference and Balabit replay. It shows impostor probability, mutual information, decision reasons and a timeline. Sessions require consent, keep annotations/identity outside numeric inputs and store state in memory. Identical immediate retries do not count as new evidence. Stop finishes complete queued windows; partial tails stay in event exports. No production account is actually blocked by the demo.

Balabit consists of remote-desktop motion. Local browser users have not been enrolled, so browser scores are unvalidated domain transfer. No real handover detection, consented participant outcome, natural class prevalence, device-change result or production trust guarantee is claimed. The proposed next study is described in [BROWSER_STUDY_PROTOCOL.md](BROWSER_STUDY_PROTOCOL.md).

Reproduction commands: [EXTENSION_REPRODUCIBILITY.md](EXTENSION_REPRODUCIBILITY.md). Actual assistance: [EXTENSION_AI_USE.md](EXTENSION_AI_USE.md). The executed notebook is `notebooks/Research_extension.ipynb` and its HTML is `output/research_extension/Research_extension.html`. The team has not supplied a verified individual task allocation, and no personal contributions or commit hashes are invented.
'''
    destination=ROOT/'docs/RESEARCH_EXTENSION_RESULTS.md';destination.write_text(text,encoding='utf-8');print(destination)


if __name__=='__main__':main()
