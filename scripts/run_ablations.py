from __future__ import annotations
import argparse, subprocess, sys
VARIANT_TO_CONFIG={'full':'configs/synthetic.yaml','no_gcae':'configs/ablations/no_gcae.yaml','no_frequency':'configs/ablations/no_frequency.yaml','no_temporal':'configs/ablations/no_temporal.yaml','no_node_semantics':'configs/ablations/no_node_semantics.yaml','no_typed_relations':'configs/ablations/no_typed_relations.yaml','no_relation_preservation':'configs/ablations/no_relation_preservation.yaml','homogeneous_gcae':'configs/ablations/homogeneous_gcae.yaml'}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--datasets',nargs='*',default=['synthetic']); ap.add_argument('--seeds',nargs='*',type=int,default=[42]); ap.add_argument('--variants',nargs='*',default=['full']); args=ap.parse_args()
    for v in args.variants: subprocess.check_call([sys.executable,'scripts/run_pipeline.py','--config',VARIANT_TO_CONFIG[v]])
if __name__=='__main__': main()
