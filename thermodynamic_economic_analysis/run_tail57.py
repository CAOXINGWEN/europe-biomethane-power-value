"""Reuse released import workers for pending tail batches, with identical solvers.

The original queues resume from the same atomic checkpoints and skip completed
months. This changes scheduling only, not model configuration or sample counts.
"""
import json,time,traceback,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import run_experiments57 as x
import run_boundary57 as b

def execute(t):
    fam,y,w,m=t
    if fam=='heat_econ':return x.run_month(t)
    return b.run_month((y,w,m))

if __name__=='__main__':
    assert json.loads((x.HERE/'qa/completion_linked.json').read_text())['successful']
    ap=argparse.ArgumentParser();ap.add_argument('--weathers',nargs='+',type=int,default=[33,28]);ap.add_argument('--tag',default='tail_assistance');a=ap.parse_args()
    assert a.tag.replace('_','').isalnum()
    tasks=[(fam,2035,w,m) for w in a.weathers for fam in ['heat_econ','boundary'] for m in range(12)]
    x.dump(x.HERE/f'qa/launch_{a.tag}.json',dict(utc=x.now(),workers=24,tasks=tasks,
       reason='Reuse the 24 workers released by the completed 36-weather import family. Identical model functions, atomic monthly checkpoints.'))
    fails=[]
    with ProcessPoolExecutor(max_workers=24) as pool:
        fs={pool.submit(execute,t):t for t in tasks}
        for i,f in enumerate(as_completed(fs)):
            try:print(json.dumps(dict(progress=f'{i+1}/{len(fs)}',result=f.result())),flush=True)
            except Exception:
                error=dict(task=fs[f],error=traceback.format_exc());fails.append(error);print(json.dumps(error),flush=True)
    x.dump(x.HERE/f'qa/completion_{a.tag}.json',dict(utc=x.now(),tasks=len(tasks),failures=fails,successful=not fails))
    if fails:raise SystemExit(1)
