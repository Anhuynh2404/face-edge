import argparse, csv, json, hashlib, platform, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch, yaml
from src.models.backbone import FaceEdge, ExportGraph, model_stats
from src.common.preprocess import synthetic_inputs


def main():
    p=argparse.ArgumentParser(); p.add_argument('--stats-only', action='store_true'); p.add_argument('--config', default='configs/phase0.yaml'); a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text()); torch.set_num_threads(1)
    Path('reports').mkdir(exist_ok=True); Path('artifacts').mkdir(exist_ok=True)
    rows=[]
    for name, c in cfg['models'].items():
        torch.manual_seed(cfg['seed']); m=FaceEdge(c,cfg['embedding_dim']).eval(); graph=ExportGraph(m).eval(); size=c['input_size']
        params, macs=model_stats(m,size); row=dict(model=name,input=size,parameters=params,macs=macs,seed=cfg['seed']); rows.append(row); print(row,flush=True)
        if a.stats_only: continue
        import onnx, onnxruntime as ort
        out=Path('artifacts')/name; out.mkdir(exist_ok=True)
        torch.save({'state_dict':m.state_dict(),'config':c,'seed':cfg['seed'],'trained':False},out/'random.pt')
        x=torch.from_numpy(synthetic_inputs(size,1,cfg['seed'])[0]); path=out/'fp32.onnx'
        torch.onnx.export(graph,x,str(path),input_names=['rgb'],output_names=['raw_embedding'],opset_version=17,do_constant_folding=True,dynamo=False)
        onnx.checker.check_model(onnx.load(path)); so=ort.SessionOptions(); so.intra_op_num_threads=1; so.inter_op_num_threads=1
        session=ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider']); errors=[]
        for sample in synthetic_inputs(size,20,cfg['seed']+1):
            with torch.inference_mode(): ref=graph(torch.from_numpy(sample)).numpy()
            actual=session.run(None,{'rgb':sample})[0]; np.testing.assert_allclose(actual,ref,rtol=1e-3,atol=1e-5); errors.append(float(np.max(np.abs(actual-ref))))
        (out/'export.json').write_text(json.dumps(dict(max_abs_error=max(errors),samples=20,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),torch=torch.__version__,onnx=onnx.__version__,ort=ort.__version__,trained=False),indent=2))
    with open('reports/architecture.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    Path('reports/architecture_environment.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),version=cfg['version'],platform=platform.platform(),python=sys.version,torch=torch.__version__,numpy=np.__version__,command=sys.argv,stats_only=a.stats_only),indent=2))

if __name__=='__main__': main()
