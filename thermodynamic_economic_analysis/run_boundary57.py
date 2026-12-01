"""Additional exact boundary solves and gross-ramp endpoint normalization.

Gross ramp must interpolate from observed Fleet to Central_2035/0.85.
It cannot divide only (Central-Fleet) by 0.85, because existing countries may
lose energy-crop supply. The initial diagnostic remains in raw monthly logs;
the `Ramp_gross` rows here are the authoritative correction used in synthesis.
"""
from __future__ import annotations
import run_experiments57 as x
from run_experiments57 import np, lp, r39, r41, HERE, dump, now, K, solve, paired
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse,time,json,hashlib,traceback,gc

def run_month(task):
    year,weather,month=task
    name=f'boundary_{year}_WS{weather:02d}_M{month+1:02d}'
    out=HERE/'results/boundary'/f'{name}.json'
    if out.is_file():return dict(name=name,cached=True)
    t=time.time();d=r39.load_merged_input(year,weather);anc=x.anchors(year,weather)
    s,e=lp.MONTH_BOUNDS[month];sh=r39.hourly_shape_for_zones(d['zones'],weather)[s:e]
    cm=r41.build_raw_country_maps(year)
    qf=sh*r39.country_twh_to_zone_mw(cm['Fleet'],year)
    qc=sh*r39.country_twh_to_zone_mw(cm['Central'],year)
    q35=sh*r39.country_twh_to_zone_mw(cm['Central_2035'],year)
    qr=qf+(year-2028)/7*(q35/.85-qf)
    dm=lp.slice_month_data(d,s,e,anc[month],anc[month+1]);eng=lp.WarmDispatchEngine(dm,year,threads=1)
    zero=np.zeros_like(qf);a0,i0=solve(eng,zero);ref0=(a0,i0,zero)
    ar,ir=solve(eng,-.4*qf);refr=(ar,ir,-.4*qf)
    rows=[]
    dd=-.4*qf+.4*qr
    st=(a0,i0) if year==2028 else solve(eng,dd)
    rows.append(paired('Ramp_gross_power','Ramp_gross','power',qr,dd,refr,st,0.,0.))
    for mode,h,k,load in [('legacy',0.,K,.03*K),('self12',.108,K*.88,.03*K*.88),
                         ('self15',.135,K*.85,.03*K*.85),('hp12',.108,K,.03*K+.036),('hp15',.135,K,.03*K+.045)]:
        dd=-.4*qf-load*qr;st=solve(eng,dd)
        rows.append(paired('Ramp_gross_'+mode,'Ramp_gross',mode,qr,dd,refr,st,h,k))
    if year==2035:
        # Treat literal 15% THERMAL demand separately from 15% fuel burned.
        for port,q,ret,ref in [('Fleet',qf,-.4*qf,refr),('Central_gate',qc,zero,ref0),('Central_gross',qc/.85,zero,ref0)]:
            for mode,h,k,load in [('self_heat15',.15,K*(1-.15/.9),.03*K*(1-.15/.9)),('hp_heat15',.15,K,.03*K+.05)]:
                dd=ret-load*q;st=solve(eng,dd)
                rows.append(paired(port+'_'+mode,port,mode,q,dd,ref,st,h,k))
        # Grid-delivery retention must affect BOTH gas delivery and electricity.
        for retention in [.985,.990,.995,1.0]:
            kd=.98*retention
            for mode,h,frac,extra in [('legacy',0,1.,0),('self15',.135,.85,0),('hp15',.135,1.,.045)]:
                load=.03*kd*frac+extra;dd=-load*qc;st=solve(eng,dd)
                row=paired(f'Central_K{retention}_{mode}','Central_gate',mode,qc,dd,ref0,st,h,kd*frac)
                row['grid_retention']=retention;row['boundary_family']='retention';rows.append(row)
    dump(out,dict(utc=now(),family='boundary',year=year,weather=weather,month=month+1,hours=e-s,rows=rows,successful=True,elapsed_s=time.time()-t))
    del eng,d,dm;gc.collect()
    print(json.dumps(dict(done=name,rows=len(rows),seconds=round(time.time()-t,1))),flush=True)
    return dict(name=name,rows=len(rows))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=16);a=ap.parse_args()
    tasks=[(y,w,m) for y in x.YEARS for w in x.REP_WEATHERS for m in range(12)]
    failures=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs={pool.submit(run_month,t):t for t in tasks}
        for i,f in enumerate(as_completed(fs)):
            try:print(json.dumps(dict(progress=f'{i+1}/{len(fs)}',result=f.result())),flush=True)
            except Exception:
                err=dict(task=fs[f],error=traceback.format_exc());failures.append(err);print(json.dumps(err),flush=True)
    dump(HERE/'qa/completion_boundary.json',dict(utc=now(),tasks=len(tasks),failures=failures,successful=not failures))
    if failures:raise SystemExit(1)
if __name__=='__main__':main()
