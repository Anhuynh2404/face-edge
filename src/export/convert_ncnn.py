"""Requires pnnx, ncnn2table, ncnn2int8 CLI from ncnn release; no downloads."""
import argparse,subprocess,tempfile,shutil,json
from pathlib import Path
import numpy as np,yaml
from src.common.preprocess import synthetic_inputs

def main():
    p=argparse.ArgumentParser(); p.add_argument('--pnnx',default='pnnx'); p.add_argument('--table',default='ncnn2table'); p.add_argument('--int8',default='ncnn2int8'); a=p.parse_args(); cfg=yaml.safe_load(Path('configs/phase0.yaml').read_text());
    for name,c in cfg['models'].items():
        d=(Path('artifacts')/name).resolve(); size=c['input_size']; cmds=[]
        def run(cmd):
            cmds.append(cmd); r=subprocess.run(cmd,cwd=d,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT); print(r.stdout); log=d/'ncnn_conversion.log';
            with log.open('a') as f: f.write(repr(cmd)+'\n'+r.stdout+'\n')
            r.check_returncode()
        run([a.pnnx,'fp32.onnx',f'inputshape=[1,3,{size},{size}]','fp16=0'])
        for ext in ('param','bin'): shutil.copyfile(d/f'fp32.ncnn.{ext}',d/f'fp32.{ext}')
        with tempfile.TemporaryDirectory() as td:
            # .npy input không có batch dimension; shape argument WHC.
            files=[]
            for j,x in enumerate(synthetic_inputs(size,64,cfg['seed']+2)):
                f=Path(td)/f'{j}.npy'; np.save(f,x[0]); files.append(str(f))
            listing=Path(td)/'calib.list'; listing.write_text('\n'.join(files)+'\n')
            run([a.table,'fp32.param','fp32.bin',str(listing),'calib.table',f'shape=[{size},{size},3]','thread=2','method=kl','type=1'])
            run([a.int8,'fp32.param','fp32.bin','int8.param','int8.bin','calib.table'])
        (d/'ncnn_conversion.json').write_text(json.dumps(dict(commands=cmds,seed=cfg['seed']+2,calibration='synthetic',trained=False),indent=2))

if __name__=='__main__': main()
