from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def contiguous_regions(mask: np.ndarray):
    starts=[]; ends=[]; in_run=False; s=0
    for i,v in enumerate(mask.astype(bool)):
        if v and not in_run:
            s=i; in_run=True
        if in_run and (not v):
            starts.append(s); ends.append(i-1); in_run=False
    if in_run:
        starts.append(s); ends.append(len(mask)-1)
    return list(zip(starts,ends))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    args=ap.parse_args()
    run=Path(args.run_dir)
    scores=np.load(run/'scores.npy')
    labels=np.load(run/'labels.npy').astype(int)
    metrics=json.loads((run/'metrics.json').read_text(encoding='utf-8'))
    threshold=float(metrics['threshold'])
    plots=run/'plots'; plots.mkdir(parents=True,exist_ok=True)
    x=np.arange(len(scores))

    plt.figure(figsize=(12,4))
    plt.plot(x,scores,color='black',linewidth=1.0,label='PS-GTF-AD score')
    plt.axhline(threshold,color='black',linestyle='--',linewidth=1.0,label='validation threshold')
    ymax=max(float(np.nanmax(scores)),threshold)*1.05 if len(scores) else 1.0
    for s,e in contiguous_regions(labels>0):
        plt.axvspan(s,e,color='0.85',alpha=0.8)
    plt.ylim(bottom=min(float(np.nanmin(scores)),0.0), top=ymax)
    plt.xlabel('Sequence endpoint index')
    plt.ylabel('Final anomaly score')
    plt.title('SMD score timeline with endpoint labels')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(plots/'score_timeline_with_labels.png',dpi=180)
    plt.savefig(plots/'score_timeline_with_labels.pdf')
    plt.close()

    normal=scores[labels==0]; anomaly=scores[labels==1]
    plt.figure(figsize=(6,4))
    bins=40
    plt.hist(normal,bins=bins,alpha=0.75,color='0.55',label='normal endpoints')
    if len(anomaly): plt.hist(anomaly,bins=bins,alpha=0.65,color='black',label='anomaly endpoints')
    plt.axvline(threshold,color='black',linestyle='--',linewidth=1.0,label='threshold')
    plt.xlabel('Final anomaly score')
    plt.ylabel('Count')
    plt.title('Score distribution')
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots/'score_distribution.png',dpi=180)
    plt.savefig(plots/'score_distribution.pdf')
    plt.close()

    pred=(scores>threshold).astype(int)
    plt.figure(figsize=(12,2.8))
    plt.step(x,labels,where='post',color='black',linewidth=1.2,label='label')
    plt.step(x,pred+1.2,where='post',color='0.35',linewidth=1.0,label='prediction + offset')
    plt.yticks([0,1,1.2,2.2],['label=0','label=1','pred=0','pred=1'])
    plt.xlabel('Sequence endpoint index')
    plt.title('Endpoint label and threshold decision')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(plots/'endpoint_decisions.png',dpi=180)
    plt.savefig(plots/'endpoint_decisions.pdf')
    plt.close()

    summary={
        'num_scores': int(len(scores)),
        'num_anomaly_endpoint_labels': int(labels.sum()),
        'num_predicted_anomalies': int(pred.sum()),
        'threshold': threshold,
        'precision': metrics.get('precision'),
        'recall': metrics.get('recall'),
        'f1': metrics.get('f1'),
        'note': 'Engineering run; not a paper result unless dataset protocol, metadata alignment, full training schedule, and baseline comparison are finalized.'
    }
    (plots/'plot_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__ == '__main__':
    main()