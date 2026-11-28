import argparse,json,platform,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path

def command(*args):
    try:
        r=subprocess.run(args,capture_output=True,text=True,timeout=10); return dict(rc=r.returncode,output=(r.stdout+r.stderr).strip())
    except Exception as e: return dict(rc=None,output=str(e))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='/dev/video0'); a=p.parse_args()
    report={'utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,'arch':platform.machine()}
    for args in [('cat','/proc/device-tree/model'),('cat','/etc/os-release'),('free','-h'),('df','-h','.'),('vcgencmd','measure_temp'),('vcgencmd','get_throttled'),('v4l2-ctl','--list-devices'),('v4l2-ctl','-d',a.device,'--list-formats-ext')]: report[' '.join(args)]=command(*args)
    cap=None
    try:
        import cv2
        cap=cv2.VideoCapture(a.device,cv2.CAP_V4L2); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        good=0; shape=None
        for _ in range(30):
            ok,frame=cap.read()
            if ok and frame is not None: good+=1; shape=list(frame.shape)
        report['camera']=dict(device=a.device,opencv=cv2.__version__,frames_ok=good,attempts=30,shape=shape,status='PASS' if good==30 else 'FAIL')
    except Exception as e: report['camera']=dict(status='ERROR',error=repr(e))
    finally:
        if cap is not None: cap.release()
    Path('reports').mkdir(exist_ok=True); path=Path('reports')/('environment_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json'); path.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print(path)

if __name__=='__main__': main()
