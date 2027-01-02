"""Build a current Midterm edition without changing recorded experiments or the historical submission."""
from pathlib import Path
from io import BytesIO
from html import escape
import argparse
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/midterm'
FONT='ResearchTimes';BOLD='ResearchTimesBold'


def fonts():
    regular=Path(os.environ.get('MIDTERM_FONT_REGULAR','C:/Windows/Fonts/times.ttf'))
    bold=Path(os.environ.get('MIDTERM_FONT_BOLD','C:/Windows/Fonts/timesbd.ttf'))
    if not regular.is_file() or not bold.is_file():
        raise FileNotFoundError('Set MIDTERM_FONT_REGULAR and MIDTERM_FONT_BOLD to Times New Roman .ttf files.')
    pdfmetrics.registerFont(TTFont(FONT,str(regular)));pdfmetrics.registerFont(TTFont(BOLD,str(bold)))
    pdfmetrics.registerFontFamily(FONT,normal=FONT,bold=BOLD,italic=FONT,boldItalic=BOLD)
    return regular


def paragraph(text,size=12,bold=False,after=7):
    return Paragraph(text,ParagraphStyle(name=f'Text{size}',fontName=BOLD if bold else FONT,fontSize=size,
        leading=size*1.17,spaceAfter=after,textColor=colors.black))


def heading(text):return paragraph(text,14,True,9)


def table(rows,widths,size=12):
    styles=[ParagraphStyle(name='Header',fontName=BOLD,fontSize=size,leading=size*1.08),
            ParagraphStyle(name='Cell',fontName=FONT,fontSize=size,leading=size*1.08)]
    cells=[[Paragraph(escape(str(value)).replace('\n','<br/>'),styles[0 if i==0 else 1]) for value in row] for i,row in enumerate(rows)]
    result=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
    result.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),
        ('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
        ('LINEBELOW',(0,0),(-1,0),.8,colors.black),('LINEBELOW',(0,1),(-1,-1),.25,colors.black)]))
    return result


def pr_figure(font_path):
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(font_path))
    with plt.rc_context({'font.family':'Times New Roman','font.size':12}):
        fig,ax=plt.subplots(figsize=(7.5,2.5))
        for stem,label,style,color in [('logistic','Logistic Regression','-','black'),('mlp','MLP','--','.4')]:
            pred=pd.read_csv(RESULTS/f'{stem}_test_predictions.csv',float_precision='round_trip')
            p,r,_=precision_recall_curve(pred.label,pred.score);ax.step(r,p,where='post',label=label,linestyle=style,color=color)
        ax.set(xlabel='Impostor recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.02));ax.legend(loc='lower left',frameon=False)
        fig.tight_layout();image=BytesIO();fig.savefig(image,format='png',dpi=180);plt.close(fig);image.seek(0);return image


def load():
    values=pd.read_csv(RESULTS/'baseline_results.csv',float_precision='round_trip')
    if values.synthetic_fixture.any():raise RuntimeError('Synthetic results cannot be submitted.')
    primary=values.loc[values.split=='session'];lr=primary.loc[primary.model=='Logistic Regression'].iloc[0]
    mlp=primary.loc[primary.model=='MLP'].iloc[0];random=values.loc[values.split=='random_rows'].iloc[0]
    return primary,lr,mlp,random


def report(destination,font_path):
    primary,lr,mlp,random=load();counts=pd.read_csv(RESULTS/'split_counts.csv');cleaning=pd.read_csv(RESULTS/'cleaning_steps.csv')
    caps=int(pd.read_csv(RESULTS/'mlp_training_diagnostics.csv').reached_iteration_limit.sum())
    story=[paragraph('Continuous authentication using mouse dynamics',16,True),
        paragraph('Uncertainty-Aware Deep Learning for Continuous Authentication in Web Applications Using Mouse Dynamics'),
        paragraph('Ramazan Ersainov<br/>Mansur Rashid'),heading('1 Key Contributions, literature review')]
    story.append(paragraph('Our question is whether uncertainty estimation can reduce unnecessary reauthentication while retaining useful takeover detection. We hypothesize that collecting more evidence for uncertain predictions can reduce false requests, with a possible delay cost. This Midterm evaluates the required baseline stage. Its main ranking metric is average precision (AP), reported as PR-AUC. Class 1 means an impostor claim.'))
    story.append(paragraph('We provide a reproducible verification experiment for known accounts, a frozen split by source session, Logistic Regression and MLP baselines, and the M1 leakage audit. Source hashes, cleaning counts, validation thresholds and complete predictions accompany the executed notebook.'))
    story.append(table([['Source','Relevant evidence and use'],
        ['Fulop et al. (2016)','Balabit provides RDP motion for ten accounts. We use it as the public baseline cohort.'],
        ['Antal & Egyed-Zsigmond (2019)','Mouse actions support intrusion detection. Their session analysis motivates explicit decision units.'],
        ['Antal & Fejer (2020)','Temporal CNNs model mouse velocity. This supports our continued sequence-model study.'],
        ['Gal & Ghahramani (2016)','Repeated dropout predictions approximate model uncertainty. Practical interruption benefits still need testing.']], [158,357]))
    story.append(Spacer(1,8));story.append(paragraph('These studies motivate our approach but do not establish our hypothesis. We distinguish window classification from session interruptions and follow training-only preprocessing principles (scikit-learn, n.d.).'))
    story.append(PageBreak());story.append(heading('2 Data and splits'))
    story.append(paragraph('We use Balabit training_files: 65 known-owner source sessions, ten accounts and 2,253,816 raw event rows. Inputs are record/client timestamps in seconds, button, state, x and y. The dataset appeared in 2016, but recording dates are unspecified. The source offers research access with citation and states no standard license. Official challenge test files and public labels remain unused.'))
    labels={'Nonfinite numeric fields':'Nonfinite numeric fields','Missing button/state':'Missing button/state','Outside coordinate range':'Coordinates outside [0, 32768)','Exact duplicate event rows':'Exact six-field event duplicates','Excluded duplicate, reversed or short sessions':'Excluded sessions','Unused incomplete window tails':'Incomplete 128-event tails','Nonfinite feature windows':'Nonfinite feature windows','Cross-session exact relative duplicate windows':'Cross-session exact windows'}
    rows=[['Ordered cleaning step','Removed','Remaining']]
    for row in cleaning.itertuples():rows.append([f'{row.step}. {labels[row.reason]}',f'{row.removed:,}',f'{row.after:,}'])
    story.append(table(rows,[315,87,113]));story.append(Spacer(1,7))
    story.append(paragraph('Steps 1-6 count event rows. Steps 7-8 count windows. The result is 17,438 non-overlapping windows of 128 retained events. Each yields a genuine claim and a simulated different-account claim. Both claims stay with their source session. Twenty-one deterministic features describe relative motion, timing, speed, turns and event fractions.'))
    rows=[['Split','Sessions','Windows','Genuine','Impostor']]
    for part in ['train','validation','test']:
        r=counts.loc[counts.split==part].iloc[0];rows.append([part,int(r.sessions),f'{int(r.windows):,}',f'{int(r.genuine):,}',f'{int(r.impostor):,}'])
    story.append(table(rows,[100,90,105,110,110]));story.append(Spacer(1,7))
    story.append(paragraph('Seed 42 assigns whole sessions within each account. This prevents movement from one session entering several primary partitions. Scalers fit train only. Code checks session/file overlap and exact/near-window overlap for every partition pair. The primary checks find zero overlap. Saved memberships and hashes fix the same split for Endterm.'))
    story.append(PageBreak());story.append(heading('3 Baselines'))
    story.append(paragraph('Each claimed account has its own model and training-fitted StandardScaler. Logistic Regression uses max_iter=500. The MLP uses 64/32 ReLU units and a 100-iteration cap, with no internal early-stopping split. Seeds are 42. Each model type uses one pooled maximum-validation-F1 threshold, choosing the higher threshold on a tie. Test data do not select settings.'))
    rows=[['Model','PR-AUC\n(AP)','F1','Precision','Recall','FPR','Train\nseconds','Infer\ns / 1,000']]
    for r in primary.itertuples():rows.append(['Logistic' if r.model=='Logistic Regression' else 'MLP',*[f'{getattr(r,k):.4f}' for k in ['pr_auc_ap','f1','precision','recall','fpr']],f'{r.train_seconds:.3f}',f'{r.inference_seconds_per_1000:.6f}'])
    story.append(table(rows,[75,61,54,67,55,53,61,89]));story.append(Spacer(1,8))
    story.append(paragraph(f'Validation thresholds are {lr.threshold:.6f} (Logistic) and {mlp.threshold:.6f} (MLP). Training includes all account models and scalers. Inference is the median of three warmed CPU batches, including routing/scaling but excluding raw feature extraction. It measures throughput, not takeover delay. Package pins and source metadata identify the measured environment.'))
    story.append(Image(pr_figure(font_path),width=485,height=162))
    story.append(paragraph(f'The MLP has higher AP ({mlp.pr_auc_ap:.4f} versus {lr.pr_auc_ap:.4f}) and recall ({mlp.recall:.1%} versus {lr.recall:.1%}). Genuine-window FPR also rises from {lr.fpr:.1%} to {mlp.fpr:.1%}. Training takes longer, and {caps}/10 MLP account fits reach the iteration cap. The main system must reduce interruptions while reporting any extra detection delay.'))
    story.append(PageBreak());story.append(heading('4 Extensions: M1 leakage audit'))
    story.append(paragraph('We train Logistic Regression again on stratified random claim-window rows, using the same eligible cohort, features and estimator settings. Each condition fits its own training scalers and selects its own validation threshold. The primary session split stays fixed.'))
    rows=[['Split','AP','F1','Precision','Recall','FPR','Train\ns','Infer\ns / 1,000']]
    for r in [lr,random]:rows.append(['Session' if r.split=='session' else 'Random',*[f'{getattr(r,k):.4f}' for k in ['pr_auc_ap','f1','precision','recall','fpr']],f'{r.train_seconds:.3f}',f'{r.inference_seconds_per_1000:.6f}'])
    story.append(table(rows,[75,61,54,67,55,53,61,89]));story.append(Spacer(1,8))
    audit=pd.read_csv(RESULTS/'leakage_audit.csv');rows=[['Train-test shared evidence','Session','Random']]
    for unit,label in [('session','Source sessions'),('file_sha256','Exact source-file hashes'),('window_hash','Exact relative windows'),('near_hash','Near-window signatures'),('claim_feature_hash','Same-account feature vectors')]:
        selected=audit.loc[(audit.left=='train')&(audit.right=='test')&(audit.unit==unit)]
        rows.append([label,*[int(selected.loc[selected.scheme==scheme,'shared_unique'].iloc[0]) for scheme in ['session','random_rows']]])
    story.append(table(rows,[315,100,100]));story.append(Spacer(1,8))
    story.append(paragraph(f'Random rows share all 65 sessions and 4,191 exact relative windows between train and test. Whole-session splitting removes these overlaps. Random AP is only {random.pr_auc_ap-lr.pr_auc_ap:+.4f} higher in this run. Different test composition and account routing prevent attributing the full difference to leakage. Published comparisons need to disclose grouping and duplication definitions.'))
    story.append(paragraph('Exact signatures use float64 relative time/displacement and event labels. Near signatures round time to 10 ms and displacement to 2 px. This coarse screen cannot exclude every similar trajectory. Ten known accounts and balanced simulated claims limit generalization. Window FPR does not equal session interruption rate.'))
    story.append(paragraph('The project has continued with CNN/MC Dropout and a local browser API, documented separately. This submission keeps the original Midterm experiment. Real browser handover and device-change evaluation still require consented recordings.'))
    story.append(PageBreak());story.append(heading('Contribution statement'))
    story.append(paragraph('The team consists of Ramazan Ersainov and Mansur Rashid. A verified individual implementation or review allocation has not been supplied. We do not assign unconfirmed completed tasks.'))
    story.append(heading('AI-use statement'))
    story.append(paragraph('OpenAI ChatGPT/Codex, using terminal/Python/Jupyter and browser automation, assisted with source recovery, implementation/debugging, literature checks, experiment verification, notebook/report preparation and English wording. Checks include raw/split hashes, saved prediction recalculation and real notebook execution. Synthetic software fixtures do not supply research metrics. The course permits limited AI uses. Generated implementation goes beyond those listed uses, so its assessment acceptability requires instructor clarification. The team must be able to explain the code and every result.'))
    story.append(heading('References'))
    references=[
        'Antal, M., & Egyed-Zsigmond, E. (2019). Intrusion detection using mouse dynamics. IET Biometrics, 8(5), 285-294. https://doi.org/10.1049/iet-bmt.2018.5126',
        'Antal, M., & Fejer, N. (2020). Mouse dynamics based user recognition using deep learning. Acta Universitatis Sapientiae, Informatica, 12(1), 39-50. https://doi.org/10.2478/ausi-2020-0003',
        'Fulop, A., Kovacs, L., Kurics, T., & Windhager-Pokol, E. (2016). Balabit Mouse Dynamics Challenge data set. https://github.com/balabit/Mouse-Dynamics-Challenge',
        'Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. Proceedings of Machine Learning Research, 48, 1050-1059. https://proceedings.mlr.press/v48/gal16.html',
        'scikit-learn. (n.d.). Common pitfalls and recommended practices. https://scikit-learn.org/stable/common_pitfalls.html']
    for reference in references:story.append(paragraph(escape(reference),after=7))
    story.append(heading('Reproduction'));story.append(paragraph('Midterm_baseline.zip contains the executed notebook, source, pinned environment and saved split files. Download the original Balabit archive separately, verify its checksum and follow the packaged README. Frozen memberships reject changed source data.'))
    SimpleDocTemplate(str(destination/'Midterm_Report.pdf'),pagesize=A4,leftMargin=40,rightMargin=40,topMargin=34,bottomMargin=34,
        title='Mouse Dynamics Continuous Authentication - Midterm',author='Ramazan Ersainov and Mansur Rashid').build(story)


def slide_text(c,text,x,y,width=880,size=24,bold=False):
    p=paragraph(text,size,bold,0);_,height=p.wrap(width,500);p.drawOn(c,x,y-height)


def slide_table(c,rows,widths,top):
    t=table(rows,widths,20);_,height=t.wrap(sum(widths),500);t.drawOn(c,44,top-height)


def slides(destination):
    primary,lr,mlp,random=load();c=canvas.Canvas(str(destination/'Midterm_slides.pdf'),pagesize=(960,540))
    c.setTitle('Mouse Dynamics - Midterm');c.setAuthor('Ramazan Ersainov and Mansur Rashid')
    def title(text):slide_text(c,text,44,495,size=32,bold=True)
    def footer(text):slide_text(c,text,44,40,width=872,size=12)
    title('Continuous authentication with mouse dynamics')
    slide_text(c,'Uncertainty-Aware Deep Learning for Continuous Authentication in Web Applications Using Mouse Dynamics',44,405,width=860,size=24)
    slide_text(c,'Can uncertainty reduce false reauthentication requests while keeping useful takeover detection?',44,284,size=26)
    slide_text(c,'Midterm baselines and M1 leakage audit',44,167,size=22)
    slide_text(c,'Ramazan Ersainov\nMansur Rashid'.replace('\n','<br/>'),44,112,size=20)
    c.showPage();title('Keep complete source sessions together')
    slide_text(c,'Balabit: 65 sessions, ten accounts, 2,253,816 raw events',44,425,size=24)
    counts=pd.read_csv(RESULTS/'split_counts.csv');rows=[['Split','Sessions','Genuine rows','Impostor rows']]
    for part in ['train','validation','test']:
        r=counts.loc[counts.split==part].iloc[0];rows.append([part,int(r.sessions),f'{int(r.genuine):,}',f'{int(r.impostor):,}'])
    slide_table(c,rows,[210,180,240,242],365)
    slide_text(c,'128-event windows. Fixed seed 42. Scaling fits train only.<br/>Both claims from one source window stay in one partition.',44,180,size=23)
    footer('Source: Balabit and executed experiment. Official challenge test files remain unused.');c.showPage()
    title('MLP improves recall and increases false alarms')
    rows=[['Model','AP','F1','Precision','Recall','FPR','Train s','Infer\ns / 1,000']]
    for r in primary.itertuples():rows.append(['Logistic' if r.model=='Logistic Regression' else 'MLP',*[f'{getattr(r,k):.4f}' for k in ['pr_auc_ap','f1','precision','recall','fpr']],f'{r.train_seconds:.3f}',f'{r.inference_seconds_per_1000:.6f}'])
    slide_table(c,rows,[130,94,94,94,94,94,100,172],415)
    slide_text(c,'MLP recall rises from 87.2% to 91.2%.<br/>Genuine-window false alarms rise from 14.3% to 18.7%.',44,238,size=24)
    slide_text(c,'Thresholds use validation only. Nine MLP fits reach the iteration cap.',44,117,size=21)
    footer('Positive class: impostor. AP = average precision. CPU batch timing excludes feature extraction.');c.showPage()
    title('Random rows share evidence across partitions')
    slide_table(c,[['Logistic split','AP','Shared sessions','Shared windows'],['Session',f'{lr.pr_auc_ap:.4f}',0,0],['Random',f'{random.pr_auc_ap:.4f}',65,'4,191']],[240,140,240,252],412)
    slide_text(c,f'Observed AP difference: {random.pr_auc_ap-lr.pr_auc_ap:+.4f}',44,240,size=28,bold=True)
    slide_text(c,'The ranking difference is modest in this run.<br/>Test composition and account routing also change.<br/>Near signatures use 10 ms and 2 px quantization.',44,177,size=23)
    footer('Source: executed M1. Exact windows and near signatures each overlap 4,191 times under random splitting.');c.showPage()
    title('Endterm needs a measured interruption tradeoff')
    slide_text(c,'Allow<br/>Collect more data<br/>Reauthenticate',54,414,width=340,size=30)
    slide_text(c,'Retain the frozen split.<br/>Compare false requests and detection delay.<br/>Evaluate consented browser handovers and device changes.',450,414,width=460,size=24)
    slide_text(c,'This Midterm establishes baselines and the leakage audit.<br/>The current CNN/MC Dropout continuation is documented separately.<br/>Real browser handover performance remains unmeasured.',44,195,size=22)
    footer('Method basis: Gal and Ghahramani (2016). Ranking quality alone does not establish fewer interruptions.');c.showPage();c.save()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=ROOT/'output/midterm_submission');args=parser.parse_args()
    destination=args.out.resolve()
    if not destination.is_relative_to(ROOT/'output') or destination==ROOT/'output/midterm':
        raise ValueError('Use a new output directory, preserving the historical output/midterm snapshot.')
    destination.mkdir(parents=True,exist_ok=True);font_path=fonts();report(destination,font_path);slides(destination)
    import nbformat
    from nbconvert import HTMLExporter
    notebook=nbformat.read(ROOT/'notebooks/Midterm_baselines.ipynb',as_version=4)
    code=[c for c in notebook.cells if c.cell_type=='code']
    if any(c.execution_count is None or any(o.output_type=='error' for o in c.outputs) for c in code):raise RuntimeError('Executed notebook required.')
    html,_=HTMLExporter().from_notebook_node(notebook);(destination/'Midterm_notebook.html').write_text(html,encoding='utf-8')
    import pypdfium2 as pdf
    pages={name:len(pdf.PdfDocument(destination/name)) for name in ['Midterm_Report.pdf','Midterm_slides.pdf']}
    if pages['Midterm_Report.pdf']>5 or not 3<=pages['Midterm_slides.pdf']<=5:raise RuntimeError(f'Page limit exceeded: {pages}')
    print(json.dumps({'output':str(destination),'pages':pages,'experiment_retrained':False},indent=2))


if __name__=='__main__':main()
