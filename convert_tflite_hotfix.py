"""FE-P0-BUG-003: explicit local test data, original ONNX protected."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import yaml
from src.common.preprocess import synthetic_inputs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_data(size, seed, cal, test):
    # Calibration: already normalized [-1, 1], identity mean/std.
    x = np.ascontiguousarray(np.concatenate(
        synthetic_inputs(size, 64, seed + 2)).transpose(0, 2, 3, 1))
    np.save(cal, x, allow_pickle=False)
    # Converter's separate RGB validation input expects [0, 1].
    v = np.ascontiguousarray(np.concatenate(
        synthetic_inputs(size, 20, seed + 5)).transpose(0, 2, 3, 1))
    np.save(test, (v + 1.0) * 0.5, allow_pickle=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cli', default='onnx2tf')
    p.add_argument('--models', nargs='+', choices=['S', 'M', 'L'], default=['S', 'M', 'L'])
    a = p.parse_args()
    cfg = yaml.safe_load(Path('configs/phase0.yaml').read_text())
    cli = shutil.which(a.cli)
    if not cli:
        raise RuntimeError('onnx2tf not found')
    env = os.environ.copy()
    env['PATH'] = str(Path(cli).absolute().parent) + os.pathsep + env.get('PATH', '')
    if not shutil.which('onnxsim', path=env['PATH']):
        raise RuntimeError('onnxsim not found in converter PATH')
    help_text = subprocess.check_output([cli, '--help'], env=env, text=True, stderr=subprocess.STDOUT)
    if '--test_data_nhwc_path' not in help_text:
        raise RuntimeError('converter does not support explicit test data')
    import tensorflow as tf
    for name in a.models:
        d = (Path('artifacts') / name).resolve()
        source = d / 'fp32.onnx'
        source_sha = digest(source)
        size = cfg['models'][name]['input_size']
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local = root / 'fp32.onnx'
            shutil.copyfile(source, local)
            cal, test, output = root/'calib.npy', root/'test.npy', root/'converted'
            make_data(size, cfg['seed'], cal, test)
            cmd = [cli, '-i', str(local), '-o', str(output),
                   '-tdnp', str(test), '-oiqt', '-qt', 'per-channel',
                   '-cind', 'rgb', str(cal), '[[[[0,0,0]]]]', '[[[[1,1,1]]]]',
                   '-iqd', 'int8', '-oqd', 'int8']
            r = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (d/'tflite_conversion.log').write_text(repr(cmd)+'\n'+r.stdout)
            print(r.stdout, flush=True)
            r.check_returncode()
            found = {}
            # Prefer full integer artifact over any other INT8 I/O candidate.
            for f in sorted(output.rglob('*.tflite'), key=lambda x: ('full_integer' not in x.name, x.name)):
                try:
                    i = tf.lite.Interpreter(model_path=str(f))
                    i.allocate_tensors()
                    inp, out = i.get_input_details()[0], i.get_output_details()[0]
                    if tuple(inp['shape']) not in ((1,size,size,3),(1,3,size,size)) or tuple(out['shape']) != (1,128):
                        continue
                    if inp['dtype'] == np.int8 and out['dtype'] == np.int8:
                        if inp['quantization'][0] > 0 and out['quantization'][0] > 0:
                            found.setdefault('int8', f)
                    elif 'float32' in f.name and inp['dtype'] == np.float32 and out['dtype'] == np.float32:
                        found.setdefault('fp32', f)
                except Exception as e:
                    print(f, repr(e), flush=True)
            if set(found) != {'fp32', 'int8'}:
                raise RuntimeError(f'missing required TFLite variants: {found}')
            if digest(source) != source_sha:
                raise RuntimeError('original ONNX checksum changed')
            outputs = {}
            for k, f in found.items():
                target = d/(k+'.tflite')
                shutil.copyfile(f, target)
                outputs[k] = {'converter_file': f.name, 'bytes': target.stat().st_size, 'sha256': digest(target)}
        record = dict(hotfix='FE-P0-BUG-003', command=cmd, source_sha256=source_sha,
                      calibration='synthetic', calibration_samples=64, seed=cfg['seed']+2,
                      test_samples=20, test_seed=cfg['seed']+5, trained=False, outputs=outputs)
        (d/'tflite_conversion.json').write_text(json.dumps(record, indent=2))
        print('[PASS]', name, json.dumps(outputs), flush=True)

if __name__ == '__main__':
    main()
