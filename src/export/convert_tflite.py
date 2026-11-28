"""Chạy trong môi trường onnx2tf riêng; kiểm tra file đầu ra trước khi benchmark."""
import argparse,shutil,subprocess,tempfile,json
from pathlib import Path
import numpy as np,yaml
from src.common.preprocess import synthetic_inputs

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cli',default='onnx2tf'); a=p.parse_args(); cfg=yaml.safe_load(Path('configs/phase0.yaml').read_text())
    help_text=subprocess.check_output([a.cli,'--help'],text=True,stderr=subprocess.STDOUT)
    flags=['-ioqd','int8'] if '--input_output_quant_dtype' in help_text else ['-iqd','int8','-oqd','int8']
    for name,c in cfg['models'].items():
        d=(Path('artifacts')/name).resolve()
        with tempfile.TemporaryDirectory() as td:
            cal=Path(td)/'calib.npy'; output=Path(td)/'converted'; np.save(cal,np.concatenate(synthetic_inputs(c['input_size'],64,cfg['seed']+2)).transpose(0,2,3,1))
            cmd=[a.cli,'-i',str(d/'fp32.onnx'),'-o',str(output),'-oiqt','-qt','per-channel','-cind','rgb',str(cal),'[[[[0,0,0]]]]','[[[[1,1,1]]]]',*flags]
            r=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT); (d/'tflite_conversion.log').write_text(repr(cmd)+'\n'+r.stdout); print(r.stdout); r.check_returncode()
            try:
                import tensorflow as tf; Interpreter=tf.lite.Interpreter
            except ImportError: from ai_edge_litert.interpreter import Interpreter
            found={}
            for f in output.rglob('*.tflite'):
                try:
                    i=Interpreter(model_path=str(f)); i.allocate_tensors(); inp=i.get_input_details()[0]; out=i.get_output_details()[0]
                    if inp['dtype']==np.int8 and out['dtype']==np.int8: found['int8']=f
                    elif 'float32' in f.name and inp['dtype']==np.float32 and out['dtype']==np.float32: found['fp32']=f
                except Exception as e: print(f,repr(e))
            if set(found)!={'fp32','int8'}: raise RuntimeError(f'missing required TFLite variants: {found}')
            for k,f in found.items(): shutil.copyfile(f,d/(k+'.tflite'))
        (d/'tflite_conversion.json').write_text(json.dumps(dict(command=cmd,calibration='synthetic',seed=cfg['seed']+2,trained=False),indent=2))

if __name__=='__main__': main()
