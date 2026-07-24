from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from ps_gtf_ad.graph.schema import GraphMetadata, LAYER_NAMES, CATEGORY_NAMES, ADJUSTABILITY_NAMES
from ps_gtf_ad.graph.normalization import build_typed_adjacency, incoming_row_normalize, weighted_semantic_adjacency

class GraphConvLayer(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__(); self.self_lin=nn.Linear(dim,dim); self.neigh_lin=nn.Linear(dim,dim); self.norm=nn.LayerNorm(dim); self.dropout=nn.Dropout(dropout)
    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        neigh=torch.einsum('ji,bid->bjd', adj, h); out=self.self_lin(h)+self.neigh_lin(neigh); return self.norm(h + self.dropout(F.gelu(out)))

class SemanticGCAE(nn.Module):
    def __init__(self, num_nodes: int, window_length: int, meta: GraphMetadata, cfg: dict):
        super().__init__(); self.meta=meta; self.num_nodes=num_nodes; self.window_length=window_length; self.ablation=cfg.get('ablation','full')
        self.lambda_sem = 0.0 if self.ablation in {'no_relation_preservation','homogeneous_gcae'} else float(cfg.get('lambda_sem',1.0))
        self.use_node_semantics = self.ablation not in {'no_node_semantics','homogeneous_gcae'}; self.homogeneous = self.ablation in {'no_typed_relations','homogeneous_gcae'}
        d_obs=int(cfg.get('d_obs',32)); d_h=int(cfg.get('d_hidden',64)); d_g=int(cfg.get('d_graph',16)); dle=int(cfg.get('layer_embedding_dim',8)); dce=int(cfg.get('category_embedding_dim',8)); dae=int(cfg.get('adjustability_embedding_dim',4))
        self.obs=nn.Sequential(nn.Linear(window_length,d_obs),nn.GELU(),nn.Linear(d_obs,d_obs),nn.GELU())
        self.layer_emb=nn.Embedding(len(LAYER_NAMES),dle); self.cat_emb=nn.Embedding(len(CATEGORY_NAMES),dce); self.adj_emb=nn.Embedding(len(ADJUSTABILITY_NAMES),dae)
        self.fuse=nn.Sequential(nn.Linear(d_obs + (dle+dce+dae if self.use_node_semantics else 0), d_h), nn.GELU())
        self.layers=nn.ModuleList([GraphConvLayer(d_h,float(cfg.get('dropout',0.1))) for _ in range(int(cfg.get('num_layers',2)))])
        self.to_z=nn.Linear(d_h,d_g); self.decoder=nn.Sequential(nn.Linear(d_g,int(cfg.get('d_dec',d_h))),nn.GELU(),nn.Linear(int(cfg.get('d_dec',d_h)),window_length))
        typed=incoming_row_normalize(build_typed_adjacency(meta, True, self.homogeneous)); self.register_buffer('typed_adj', typed)
        self.relation_logits=nn.Parameter(torch.zeros(typed.shape[0])); self.register_buffer('edge_omega', torch.ones(meta.num_relations))
    def encode(self, q: torch.Tensor) -> torch.Tensor:
        assert q.ndim == 3, f'q must be [B,N,L], got {q.shape}'; b,n,l=q.shape; assert n==self.num_nodes and l==self.window_length
        chunks=[self.obs(q)]
        if self.use_node_semantics:
            chunks += [self.layer_emb(self.meta.layer_ids.to(q.device)).unsqueeze(0).expand(b,-1,-1), self.cat_emb(self.meta.category_ids.to(q.device)).unsqueeze(0).expand(b,-1,-1), self.adj_emb(self.meta.adjustability_ids.to(q.device)).unsqueeze(0).expand(b,-1,-1)]
        h=self.fuse(torch.cat(chunks, dim=-1)); asem,_=weighted_semantic_adjacency(self.typed_adj,self.relation_logits)
        for layer in self.layers: h=layer(h,asem)
        return self.to_z(h)
    def relation_loss(self, q: torch.Tensor, q_hat: torch.Tensor) -> torch.Tensor:
        if self.lambda_sem == 0.0 or self.meta.num_edges == 0: return q.new_tensor(0.0)
        src=self.meta.edge_index[0].to(q.device); dst=self.meta.edge_index[1].to(q.device); et=self.meta.edge_type.to(q.device)
        delta=q[:,dst,:]-q[:,src,:]; delta_hat=q_hat[:,dst,:]-q_hat[:,src,:]; per_edge=(delta-delta_hat).pow(2).mean(dim=(0,2))
        if self.homogeneous:
            return per_edge.mean()
        terms=[]
        omega=self.edge_omega.to(q.device)
        for r in range(self.meta.num_relations):
            mask=(et==r)
            if mask.any(): terms.append(omega[r]*per_edge[mask].mean())
        return torch.stack(terms).mean() if terms else q.new_tensor(0.0)
    def forward(self, q: torch.Tensor) -> dict[str, torch.Tensor]:
        z=self.encode(q); q_hat=self.decoder(z); node_loss=F.mse_loss(q_hat,q); rel_loss=self.relation_loss(q,q_hat); _,alpha=weighted_semantic_adjacency(self.typed_adj,self.relation_logits)
        return {'z':z,'q_hat':q_hat,'node_loss':node_loss,'relation_loss':rel_loss,'total_loss':node_loss+self.lambda_sem*rel_loss,'relation_weights':alpha}

