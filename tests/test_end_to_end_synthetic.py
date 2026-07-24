import json, subprocess, sys
from pathlib import Path

def test_end_to_end_synthetic():
    repo=Path(__file__).resolve().parents[1]; subprocess.check_call([sys.executable,str(repo/'scripts'/'run_pipeline.py'),'--config',str(repo/'configs'/'synthetic.yaml')],cwd=repo)
    metrics=json.loads((repo/'results'/'synthetic_smoke'/'metrics.json').read_text()); assert metrics['synthetic'] is True; assert 0 <= metrics['f1'] <= 1; assert (repo/'results'/'synthetic_smoke'/'diagnosis'/'diagnostic_report.json').exists()
