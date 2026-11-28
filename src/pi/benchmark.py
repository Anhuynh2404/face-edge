"""Mỗi cấu hình chạy trong process riêng để RSS peak không lẫn runtime khác."""
import argparse, csv, hashlib, importlib.metadata, json, os, platform, resource, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from src.common.preprocess import synthetic_inputs, l2_normalize


def probe(*cmd):
    try: return subprocess.check_output(cmd,text=True,stderr=subprocess.STDOUT,timeout=5).strip()
    except (OSError,subprocess.SubprocessError): return 'unavailable'


def hardware():
    p=Path('/proc/device-tree/model'); board=p.read_bytes().rstrip(b'\0').decode() if p.exists() else 'unknown'
    return dict(board=board,arch=platform.machine(),os=platform.platform(),python=sys.version,temperature=probe('vcgencmd','measure_temp'),throttled=probe('vcgencmd','get_throttled'),mem=probe('free','-m'))


def load(runtime, path, threads, size, precision):
    if runtime=='ort':
        import onnxruntime as ort
        so=ort.SessionOptions(); so.intra_op_num_threads=threads; so.inter_op_num_threads=1; so.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        s=ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider']); name=s.get_inputs()[0].name
        return lambda x:s.run(None,{name:x})[0],ort.__version__
    if runtime=='tflite':
        try: from tflite_runtime.interpreter import Interpreter
        except ImportError: from ai_edge_litert.interpreter import Interpreter
        s=Interpreter(model_path=str(path),num_threads=threads); s.allocate_tensors(); i=s.get_input_details()[0]; o=s.get_output_details()[0]
        if precision=='int8' and (i['dtype'] not in (np.int8,np.uint8) or o['dtype'] not in (np.int8,np.uint8)): raise ValueError('expected integer IO')
        def run(x):
            if tuple(i['shape'])==(1,size,size,3): x=x.transpose(0,2,3,1)
            elif tuple(i['shape'])!=(1,3,size,size): raise ValueError('unknown input layout')
            if np.issubdtype(i['dtype'],np.integer):
                scale,zero=i['quantization']; assert scale>0; lim=np.iinfo(i['dtype']); x=np.clip(np.rint(x/scale+zero),lim.min,lim.max).astype(i['dtype'])
            s.set_tensor(i['index'],np.ascontiguousarray(x)); s.invoke(); y=s.get_tensor(o['index'])
            if np.issubdtype(y.dtype,np.integer):
                scale,zero=o['quantization']; assert scale>0; y=(y.astype(np.float32)-zero)*scale
            return y
        try: version=importlib.metadata.version('tflite-runtime')
        except importlib.metadata.PackageNotFoundError: version=importlib.metadata.version('ai-edge-litert')
        return run,version
    if runtime=='ncnn':
        import ncnn
        s=ncnn.Net(); s.opt.num_threads=threads; s.opt.use_vulkan_compute=False; s.opt.use_int8_inference=(precision=='int8'); s.opt.use_fp16_storage=False; s.opt.use_fp16_arithmetic=False; s.opt.use_fp16_packed=False
        lines=[line.split() for line in path.read_text().splitlines()[2:] if line.strip()]; inputs=[l[4] for l in lines if l[0]=='Input']; consumed={b for l in lines for b in l[4:4+int(l[2])]}; outputs=[b for l in lines for b in l[4+int(l[2]):4+int(l[2])+int(l[3])] if b not in consumed]
        if len(inputs)!=1 or len(outputs)!=1: raise ValueError(f'unexpected ncnn IO: {inputs} {outputs}')
        if precision=='int8' and not any(l[0] in ('Convolution','ConvolutionDepthWise','InnerProduct') and any(t.startswith('8=') and t!='8=0' for t in l[4+int(l[2])+int(l[3]):]) for l in lines): raise ValueError('no int8 convolution flags in ncnn param')
        if s.load_param(str(path))!=0 or s.load_model(str(path.with_suffix('.bin')))!=0: raise RuntimeError('ncnn load failed')
        def run(x):
            ex=s.create_extractor(); mat=ncnn.Mat(np.ascontiguousarray(x[0])).clone()
            if ex.input(inputs[0],mat)!=0: raise RuntimeError('ncnn input failed')
            rc,y=ex.extract(outputs[0]);
            if rc!=0: raise RuntimeError('ncnn extract failed')
            return np.array(y).copy()
        return run,importlib.metadata.version('ncnn')
    raise ValueError(runtime)


def model_path(model,runtime,precision):
    d=Path('artifacts')/model
    return d/(precision+'.'+{'ort':'onnx','tflite':'tflite','ncnn':'param'}[runtime])


def worker(a):
    path=model_path(a.model,a.runtime,a.precision); before=hardware(); files=[path]+([path.with_suffix('.bin')] if a.runtime=='ncnn' else [])
    if not all(x.is_file() for x in files): raise FileNotFoundError(str(files))
    run,ver=load(a.runtime,path,a.threads,a.size,a.precision)
    samples=synthetic_inputs(a.size,8,a.seed+4)
    for j in range(a.warmup): l2_normalize(run(samples[j%len(samples)]))
    times=[]
    for j in range(a.iterations):
        start=time.perf_counter_ns(); l2_normalize(run(samples[j%len(samples)])); times.append((time.perf_counter_ns()-start)/1e6)
    after=hardware(); row=dict(status='OK',model=a.model,runtime=a.runtime,runtime_version=ver,precision=a.precision,threads=a.threads,input_size=a.size,warmup=a.warmup,iterations=a.iterations,seed=a.seed,mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,model_bytes=sum(x.stat().st_size for x in files),sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in files},before=before,after=after,utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,version='0.1.0-dev',times_ms=times)
    print(json.dumps(row))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--worker',action='store_true'); p.add_argument('--model',choices=['S','M','L']); p.add_argument('--runtime',choices=['ort','tflite','ncnn']); p.add_argument('--precision',choices=['fp32','int8']); p.add_argument('--threads',type=int,choices=[1,2,4]); p.add_argument('--size',type=int,default=112); p.add_argument('--seed',type=int,default=42); p.add_argument('--warmup',type=int,default=20); p.add_argument('--iterations',type=int,default=200); p.add_argument('--runtimes',nargs='+',choices=['ort','tflite','ncnn'],default=['ort','tflite','ncnn']); p.add_argument('--precisions',nargs='+',choices=['fp32','int8'],default=['fp32','int8']); a=p.parse_args()
    if a.warmup<0 or a.iterations<1: p.error('invalid iteration count')
    if a.worker: return worker(a)
    out=Path('reports')/('pi_benchmark_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')); out.mkdir(parents=True); rows=[]
    for model in ('S','M','L'):
        for runtime in a.runtimes:
            for precision in a.precisions:
                for threads in (1,2,4):
                    key=f'{model}_{runtime}_{precision}_{threads}'; cmd=[sys.executable,'-m','src.pi.benchmark','--worker','--model',model,'--runtime',runtime,'--precision',precision,'--threads',str(threads),'--size',str(a.size),'--seed',str(a.seed),'--warmup',str(a.warmup),'--iterations',str(a.iterations)]
                    env=os.environ.copy(); env.update(OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                    row=dict(status='ERROR',model=model,runtime=runtime,precision=precision,threads=threads,command=cmd)
                    try:
                        r=subprocess.run(cmd,env=env,text=True,capture_output=True,timeout=900); (out/(key+'.log')).write_text(r.stdout+'\nSTDERR:\n'+r.stderr)
                        if r.returncode: row['error']=f'exit {r.returncode}; see log'
                        else: row=json.loads(r.stdout.strip().splitlines()[-1])
                    except Exception as e: row['error']=repr(e); (out/(key+'.log')).write_text(repr(e))
                    (out/(key+'.json')).write_text(json.dumps(row,indent=2)); rows.append(row); print(key,row['status'],row.get('p95_ms',row.get('error')),flush=True)
                    fields=['status','model','runtime','runtime_version','precision','threads','input_size','warmup','iterations','seed','mean_ms','median_ms','p95_ms','peak_rss_mib','model_bytes','temp_before','temp_after','throttle_before','throttle_after','error']
                    with (out/'summary.csv').open('w',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader()
                        for x in rows: w.writerow(dict(x,temp_before=x.get('before',{}).get('temperature'),temp_after=x.get('after',{}).get('temperature'),throttle_before=x.get('before',{}).get('throttled'),throttle_after=x.get('after',{}).get('throttled')))
    print('Reports:',out)

if __name__=='__main__': main()
