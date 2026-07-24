from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ps_gtf_ad.utils.io import ensure_dir
from .node_evidence import node_scores
from .edge_evidence import edge_scores
from .layer_evidence import layer_scores
from .path_evidence import top_paths

def generate_diagnosis(q,q_hat,score,threshold,meta,out_dir,top_k_nodes=10,top_k_edges=20,top_k_paths_n=5,max_path_length=5):
    out_dir=ensure_dir(out_dir); reports=[]
    for idx,s in enumerate(score):
        if s <= threshold: continue
        raw,mean=node_scores(q[idx],q_hat[idx]); es=edge_scores(q[idx],q_hat[idx],meta); n_ord=np.argsort(-raw)[:top_k_nodes]; e_ord=np.argsort(-es)[:top_k_edges]
        rep={'window_index':int(idx),'score':float(s),'threshold':float(threshold),'top_nodes':[{'node':meta.node_names[i],'raw_score':float(raw[i]),'mean_score':float(mean[i])} for i in n_ord],'top_edges':[{'source':meta.node_names[int(meta.edge_index[0,e])],'target':meta.node_names[int(meta.edge_index[1,e])],'relation_type':meta.relation_names[int(meta.edge_type[e])],'score':float(es[e])} for e in e_ord],'layer_scores':layer_scores(raw,meta),'top_paths':top_paths(meta,es,top_k_nodes,top_k_edges,max_path_length,top_k_paths_n)}
        reports.append(rep)
    pd.DataFrame([x for r in reports for x in r['top_nodes']]).to_csv(out_dir/'node_scores.csv',index=False)
    pd.DataFrame([x for r in reports for x in r['top_edges']]).to_csv(out_dir/'edge_scores.csv',index=False)
    pd.DataFrame([{'window_index':r['window_index'],**r['layer_scores']} for r in reports]).to_csv(out_dir/'layer_scores.csv',index=False)
    (out_dir/'diagnostic_report.json').write_text(json.dumps(reports,indent=2),encoding='utf-8'); (out_dir/'top_paths.json').write_text(json.dumps([r['top_paths'] for r in reports],indent=2),encoding='utf-8')
    if reports:
        first=reports[0]['window_index']; _,mean=node_scores(q[first],q_hat[first]); plt.figure(figsize=(6,3)); plt.imshow(mean[None,:],aspect='auto',cmap='magma'); plt.colorbar(); plt.yticks([]); plt.xticks(range(len(meta.node_names)),meta.node_names,rotation=90,fontsize=6); plt.tight_layout(); plt.savefig(out_dir/'residual_heatmap.png',dpi=150); plt.close()
    (out_dir/'diagnostic_report.md').write_text('Diagnosis generated only for windows whose final score exceeds the validation-calibrated threshold. Paths are graph-supported diagnostic hypotheses.\n',encoding='utf-8')
    return reports
