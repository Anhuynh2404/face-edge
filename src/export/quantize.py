"""Phase 0 static QDQ INT8; dữ liệu tổng hợp, không dùng cho model production."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import yaml
from src.common.preprocess import synthetic_inputs, l2_normalize


def main():
    from onnxruntime.quantization import CalibrationDataReader, quantize_static, QuantFormat, QuantType, CalibrationMethod
    import onnx, onnxruntime as ort
    p=argparse.ArgumentParser(); p.add_argument('--samples',type=int,default=64); a=p.parse_args(); cfg=yaml.safe_load(Path('configs/phase0.yaml').read_text())
    class Reader(CalibrationDataReader):
        def __init__(self, arrays): self.arrays=arrays; self.rewind()
        def get_next(self): return next(self.iterator,None)
        def rewind(self): self.iterator=iter([{'rgb':x} for x in self.arrays])
    for name,c in cfg['models'].items():
        d=Path('artifacts')/name; fp=d/'fp32.onnx'; q=d/'int8.onnx'
        arrays=synthetic_inputs(c['input_size'],a.samples,cfg['seed']+2)
        quantize_static(str(fp),str(q),Reader(arrays),quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,calibrate_method=CalibrationMethod.MinMax,op_types_to_quantize=['Conv','Gemm','MatMul','Add'])
        graph=onnx.load(q); onnx.checker.check_model(graph); assert any(n.op_type=='QuantizeLinear' for n in graph.graph.node); assert any(t.data_type==onnx.TensorProto.INT8 and len(t.dims)>=2 for t in graph.graph.initializer)
        so=ort.SessionOptions(); so.intra_op_num_threads=1; so.inter_op_num_threads=1
        f,s=[ort.InferenceSession(str(x),sess_options=so,providers=['CPUExecutionProvider']) for x in (fp,q)]
        cos=[]
        for x in synthetic_inputs(c['input_size'],20,cfg['seed']+3):
            u,v=[l2_normalize(k.run(None,{'rgb':x})[0]) for k in (f,s)]; cos.append(float(u@v))
        info=dict(calibration='synthetic_uniform_not_face_data',samples=a.samples,seed=cfg['seed']+2,format='QDQ S8S8 per-channel',bytes=q.stat().st_size,sha256=hashlib.sha256(q.read_bytes()).hexdigest(),synthetic_cosine_mean=float(np.mean(cos)),synthetic_cosine_min=min(cos),onnxruntime=ort.__version__)
        (d/'quantize.json').write_text(json.dumps(info,indent=2)); print(name,info)

if __name__=='__main__': main()
