"""Kiểm tra graph giữa runtime trên dữ liệu giả lập; không phải accuracy."""
import argparse,json
from pathlib import Path
import numpy as np
from src.common.preprocess import synthetic_inputs,l2_normalize
from src.pi.benchmark import load,model_path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--runtimes',nargs='+',default=['ort','tflite','ncnn'],choices=['ort','tflite','ncnn']); a=p.parse_args(); rows=[]
    for name in ('S','M','L'):
        xs=synthetic_inputs(112,20,47)
        try:
            ref,_=load('ort',model_path(name,'ort','fp32'),1,112,'fp32'); ys=[l2_normalize(ref(x)) for x in xs]
        except Exception as e:
            rows.append(dict(model=name,status='ERROR',error=repr(e))); continue
        for rt in a.runtimes:
            for prec in ('fp32','int8'):
                row=dict(model=name,runtime=rt,precision=prec,samples=20,seed=47)
                try:
                    run,ver=load(rt,model_path(name,rt,prec),1,112,prec); cos=[float(y@l2_normalize(run(x))) for x,y in zip(xs,ys)]; row.update(status='OK',runtime_version=ver,cosine_min=min(cos),cosine_mean=float(np.mean(cos)))
                except Exception as e: row.update(status='ERROR',error=repr(e))
                rows.append(row)
    Path('reports/runtime_verification.json').write_text(json.dumps(rows,indent=2)); print(json.dumps(rows,indent=2))

if __name__=='__main__': main()
