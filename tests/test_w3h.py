from pathlib import Path
import json,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def test_w3h_weight_roster_and_r0_parity():
    out=ROOT/'results/g3w3/w3h/weights'; assert json.loads((out/'r0_parity.json').read_text())['all_close'];r=pd.read_csv(out/'weight_ranking.csv');assert set(r.arm)=={'R0','R1','R2','R3'};assert json.loads((out/'weight_winner.json').read_text())['share'] in [.0725,.15,.25,.35]
def test_w3h_feature_pilot_common_roster():
    out=ROOT/'results/g3w3/w3h/feature';d=pd.read_csv(out/'roster.csv');assert d.path.is_unique and not d.split.eq('test').any();assert d.split.value_counts().to_dict()=={'train':3848,'calibration':3600,'select':3600,'oldval':2048};a=json.loads((out/'dinov3_l16_protocol.json').read_text());b=json.loads((out/'clip_l14_protocol.json').read_text());assert a['roster_sha256']==b['roster_sha256'];s=pd.read_csv(out/'feature_summary.csv');assert set(s.arm)=={'DINO3AVG','DINO3AVG_CLS','CLIP18CLS'}
