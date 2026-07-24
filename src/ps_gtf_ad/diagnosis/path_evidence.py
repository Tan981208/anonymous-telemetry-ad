from __future__ import annotations
import networkx as nx
import numpy as np
from ps_gtf_ad.graph.schema import GraphMetadata

def top_paths(meta: GraphMetadata, edge_score: np.ndarray, top_k_nodes=5, top_k_edges=10, max_path_length=5, top_k_paths=5):
    g=nx.DiGraph(); [g.add_node(i,name=n) for i,n in enumerate(meta.node_names)]
    for idx,(s,d) in enumerate(meta.edge_index.t().cpu().numpy()): g.add_edge(int(s),int(d),score=float(edge_score[idx]),edge_id=idx)
    high=set(np.argsort(-edge_score)[:min(top_k_edges,len(edge_score))].tolist()); paths=[]
    for s in g.nodes:
        for d in g.nodes:
            if s==d: continue
            for path in nx.all_simple_paths(g,s,d,cutoff=max_path_length):
                eids=[]; vals=[]
                for a,b in zip(path[:-1],path[1:]): eids.append(g[a][b]['edge_id']); vals.append(g[a][b]['score'])
                if set(eids)&high: paths.append({'nodes':[meta.node_names[i] for i in path],'edge_ids':eids,'score':float(np.mean(vals)),'description':'graph-supported propagation-path hypothesis'})
    return sorted(paths,key=lambda x:-x['score'])[:top_k_paths]
