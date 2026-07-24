from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from ps_gtf_ad.config import load_config, resolve_device
from ps_gtf_ad.utils.reproducibility import set_seed
from ps_gtf_ad.utils.io import ensure_dir, save_json, save_yaml, stable_hash
from ps_gtf_ad.data.factory import load_dataset
from ps_gtf_ad.data.window_dataset import make_windows, make_window_labels, WindowDataset, standardize_from_train
from ps_gtf_ad.data.sequence_dataset import make_embedding_sequences, SequenceDataset
from ps_gtf_ad.models.semantic_gcae import SemanticGCAE
from ps_gtf_ad.models.temporal_branch import TemporalBranch
from ps_gtf_ad.models.spectral_branch import SpectralBranch
from ps_gtf_ad.models.fusion import FusionCalibrator
from ps_gtf_ad.training.embedding_cache import encode_windows
from ps_gtf_ad.evaluation.metrics import precision_recall_f1
from ps_gtf_ad.diagnosis.report import generate_diagnosis

def train_simple(model, loader, epochs, lr, device, key):
    opt=torch.optim.Adam(model.parameters(),lr=lr); logs=[]
    for ep in range(epochs):
        vals=[]; model.train()
        for batch in loader:
            x=batch[0] if isinstance(batch,(list,tuple)) else batch; x=x.to(device); opt.zero_grad(); out=model(x); loss=out[key]; loss.backward(); opt.step(); vals.append(float(loss.detach().cpu()))
        logs.append({'epoch':ep+1,'loss':float(np.mean(vals))})
    return logs

def batched_scores(model, seqs, key, batch, device):
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(seqs),batch): out.append(model(torch.as_tensor(seqs[i:i+batch],dtype=torch.float32,device=device))[key].cpu().numpy())
    return np.concatenate(out)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); args=ap.parse_args(); cfg=load_config(args.config); set_seed(int(cfg.get('seed',42))); device=resolve_device(cfg.get('device','auto')); run_dir=ensure_dir(cfg.get('run_dir','results/default')); save_yaml(cfg,run_dir/'config_resolved.yaml')
    data=load_dataset(cfg['data'],seed=int(cfg.get('seed',42))); (train,val,test),scaler=standardize_from_train(data.train_values,data.train_values,data.val_values,data.test_values)
    L=int(cfg['data']['window_length']); stride=int(cfg['data']['stride']); ctx=int(cfg['data']['temporal_context']); batch=int(cfg['training']['batch_size']); lr=float(cfg['training']['learning_rate'])
    train_w,train_ends=make_windows(train,L,stride); val_w,val_ends=make_windows(val,L,stride); test_w,test_ends=make_windows(test,L,stride); test_win_labels=make_window_labels(data.test_labels,test_ends,L,cfg['data'].get('label_alignment','endpoint'))
    gcae=SemanticGCAE(data.graph_metadata.num_nodes,L,data.graph_metadata,cfg['gcae']).to(device); g_logs=train_simple(gcae,DataLoader(WindowDataset(train_w),batch_size=batch,shuffle=True),int(cfg['training']['max_epochs_gcae']),lr,device,'total_loss')
    train_emb=encode_windows(gcae,train_w,batch,device); val_emb=encode_windows(gcae,val_w,batch,device); test_emb=encode_windows(gcae,test_w,batch,device); assert train_emb.shape[1]==data.graph_metadata.num_nodes*int(cfg['gcae']['d_graph'])
    train_seq,_,_=make_embedding_sequences(train_emb,ctx); val_seq,_,_=make_embedding_sequences(val_emb,ctx); test_seq,test_labels,_=make_embedding_sequences(test_emb,ctx,test_win_labels,test_ends)
    temporal=TemporalBranch(train_seq.shape[-1],cfg['temporal']).to(device); t_logs=train_simple(temporal,DataLoader(SequenceDataset(train_seq),batch_size=batch,shuffle=True),int(cfg['training']['max_epochs_temporal']),lr,device,'loss')
    val_temp=batched_scores(temporal,val_seq,'temporal_score',batch,device); test_temp=batched_scores(temporal,test_seq,'temporal_score',batch,device)
    spectral=SpectralBranch(cfg['spectral'],seed=int(cfg.get('seed',42))).to(device); spectral.fit_regimes(train_seq); opt=torch.optim.Adam(spectral.parameters(),lr=lr)
    for _ in range(int(cfg['training']['max_epochs_spectral'])):
        spectral.train()
        for i in range(0,len(train_seq),batch):
            x=torch.as_tensor(train_seq[i:i+batch],dtype=torch.float32,device=device); opt.zero_grad(); loss=spectral.training_loss(x); loss.backward(); opt.step()
    val_freq=batched_scores(spectral,val_seq,'frequency_score_raw',batch,device); test_freq=batched_scores(spectral,test_seq,'frequency_score_raw',batch,device)
    fusion=FusionCalibrator(cfg['fusion']['alpha'],cfg['fusion']['gamma'],cfg['fusion']['threshold_quantile'],cfg['fusion']['covariance_epsilon']).fit(val_temp,val_freq); final=fusion.score(test_temp,test_freq); metrics=precision_recall_f1(final,test_labels,fusion.threshold); metrics.update({'evaluation_level':'window_endpoint','label_alignment':cfg['data'].get('label_alignment','endpoint'),'point_adjustment':False,'threshold_source':'normal_validation','synthetic':data.synthetic})
    np.save(run_dir/'scores.npy',final); np.save(run_dir/'labels.npy',test_labels); save_json(metrics,run_dir/'metrics.json'); save_json(fusion.to_dict(),run_dir/'calibration.json'); save_json({'gcae':g_logs,'temporal':t_logs},run_dir/'train_log.json'); save_json({'graph_metadata_hash':stable_hash(data.graph_metadata.to_dict()),'dataset':data.dataset_name},run_dir/'environment.json')
    gcae.eval(); qh=[]
    with torch.no_grad():
        for i in range(0,len(test_w),batch): qh.append(gcae(torch.as_tensor(test_w[i:i+batch],dtype=torch.float32,device=device))['q_hat'].cpu().numpy())
    q_hat_win=np.concatenate(qh); q_seq=test_w[ctx-1:ctx-1+len(final)]; qh_seq=q_hat_win[ctx-1:ctx-1+len(final)]
    generate_diagnosis(q_seq,qh_seq,final,fusion.threshold,data.graph_metadata,run_dir/'diagnosis',cfg['diagnosis']['top_k_nodes'],cfg['diagnosis']['top_k_edges'],cfg['diagnosis']['top_k_paths'],cfg['diagnosis']['max_path_length'])
    print('[OK] pipeline complete'); print(metrics)
if __name__=='__main__': main()

