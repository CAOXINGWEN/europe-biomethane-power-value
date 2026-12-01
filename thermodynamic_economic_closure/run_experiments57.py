"""Independent v20-review numerical supplement; NEVER writes manuscript files.

Monthly chronological 46-zone LP, inherited annual hydro anchors. New gas-linked
import anchors are solved with the same price as the hourly LP. Outputs contain
full objective decomposition, paired emissions, endogenous prices and audit data.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, time, gc, argparse, traceback, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
V39 = ROOT / 'dataset_one/53_pan_europe_biomethane_v39'
V41 = ROOT / 'dataset_one/55_pan_europe_closure_v41'
for _p in (V39/'scripts', V41/'scripts', ROOT/'dataset_one/39_public_validation_system_comparison_v27/validation/solver_vendor'):
    sys.path.insert(0, str(_p))
import numpy as np
import pandas as pd
import coptpy as cp
import run_v39_suite as r39
import run_v41_closure as r41
import accounting39 as acc
import lp_external57 as lp
from common39 import YEARS, REP_WEATHERS, dump, now
K = 0.9408
G = acc.EF['GWP100']['gas']
LEAK = .025*.072*27
SD = ROOT/'manuscript/revision_v20_en/source_data'
COSTS = pd.read_csv(SD/'eraa_dispatch_costs.csv').set_index('year')

def anchors(year, weather, linked=False):
    if not linked:
        p = V39/f'results/hydro_anchors/anc_{year}_WS{weather:02d}.npy'
        if not p.is_file():
            raise FileNotFoundError(f'Frozen baseline anchors missing: {p}')
        return np.load(p)
    p = HERE/f'results/anchors/linked_{year}_WS{weather:02d}.npy'
    if p.is_file(): return np.load(p)
    d = r39.load_merged_input(year, weather)
    d['external_price'] = import_price(year)
    t = time.time()
    a = np.array(lp.solve_6h_hydro_anchors(d,year,threads=1))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.npy'); np.save(tmp,a); tmp.replace(p)
    dump(p.with_suffix('.json'),dict(year=year,weather=weather,external_price=d['external_price'],
         seconds=time.time()-t,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),utc=now()))
    return a

def import_price(year):
    return float(100*COSTS.loc[year,'gas_CCGT_EUR_per_MWhe']/COSTS.loc[2028,'gas_CCGT_EUR_per_MWhe'])

def solve(eng, delta, include_dual=True):
    """Solve changed fixed generation; preserve current optimal basis for warm starts."""
    dd=-delta; m=eng.model
    bal=(eng.base_bal_rhs+dd).ravel()
    m.setInfo(cp.COPT.Info.LB,eng._bal_constrs,bal)
    m.setInfo(cp.COPT.Info.UB,eng._bal_constrs,bal)
    if eng._idsr_ub_constrs is not None:
        m.setInfo(cp.COPT.Info.UB,eng._idsr_ub_constrs,np.maximum(0,eng.eff_demand+dd-eng.ibase_node).ravel())
    m.setInfo(cp.COPT.Info.UB,eng._spill_vars,np.maximum(0,eng.spill_ub0-dd).ravel())
    m.setInfo(cp.COPT.Info.UB,eng._uns_vars,np.maximum(0,eng.eff_demand+dd+eng.iextra_node).ravel())
    t=time.time(); m.solve()
    status=int(m.getAttr(cp.COPT.Attr.LpStatus))
    if status != cp.COPT.OPTIMAL:
        m.setParam('LpMethod',2);m.setParam('Crossover',1);m.solve();m.setParam('LpMethod',1)
        status=int(m.getAttr(cp.COPT.Attr.LpStatus))
    if status != cp.COPT.OPTIMAL: raise RuntimeError(f'LP status {status}')
    x=np.asarray(m.getValues(),dtype=float)
    a=eng._unpack(x,np.zeros((eng.T,eng.Z)),include_dual)
    d=eng.d
    parts={
      'gas':float((a['gas']*d['gas_cost']).sum()),
      'other_generation':float((a['thermal_dispatch']*d['thermal_cost']).sum()),
      'hydrogen_generation':float((a['hydrogen']*d['hydrogen_cost_eur_per_MWh']).sum()),
      'external_import':float(a['external_import'].sum()*float(d.get('external_price',100))),
      'demand_response':float(a['dsr'].sum()*2000),
      'unserved_penalty':float(a['unserved'].sum()*eng.voll),
      'flex_utility':-float((a.get('flex_consumption',np.array([]))*a.get('flex_price',np.array([]))).sum()),
      'tie_break':float(.001*(x[eng.hg].sum()+x[eng.hp].sum()+x[eng.bc].sum()+x[eng.bd].sum())+.0001*(x[eng.hw].sum()+x[eng.flow].sum())),
    }
    obj=float(m.objval)
    assert abs(sum(parts.values())-obj)<max(1e-3,abs(obj)*1e-8),(parts,obj)
    _,fuel=acc.generation(a)
    combustion=sum(fuel[k]*acc.COMB[k] for k in acc.FOSSIL)
    ets=combustion*float(COSTS.loc[eng.year,'CO2_price_EUR_per_t'])
    info=dict(objective_eur=obj,objective_parts=parts,ets_eur=ets,
         net_welfare_cost_ex_ets_eur=obj-ets,
         resource_cost_ex_ets_eur=sum(parts[k] for k in ['gas','other_generation','hydrogen_generation','external_import','demand_response'])-ets,
         net_value_cost_ex_ets_ex_eens_eur=obj-ets-parts['unserved_penalty'],
         combustion_t=combustion,solve_s=time.time()-t,lp_status=status)
    return a,info

def paired(name, port, mode, q, delta, reference, state, heat, delivered_factor):
    ref_a,ref_i,ref_delta=reference; a,info=state
    b=float(q.sum()); pm=acc.pair_metrics(a,ref_a,B_MWh=b)
    balance=sum(v for k,v in pm.items() if k.startswith('balance_'))
    residual=float((delta-ref_delta).sum()-balance)
    assert abs(residual)<max(1e-2,b*1e-7),(name,residual,b)
    power=mode=='power'
    row=dict(name=name,portfolio=port,mode=mode,B_raw_MWh=b,heat_need_MWh=heat*b,
         delivered_CH4_MWh=delivered_factor*b,
         grid_load_MWh=float((-delta+ref_delta).sum()) if not power else 0.,
         electricity_MWh=.4*b if power else 0.,
         exportable_CHP_heat_MWh=max(0.,.488-heat)*b if power else 0.,
         balance_residual_MWh=residual,
         fossil_displaced_MWh=pm['fossil_fuel_displaced_MWh'],
         avoided_GWP100_t=pm['avoided_GWP100_t'],
         avoided_GWP20_t=pm['avoided_GWP20_t'],
         avoided_combustion_t=pm['avoided_combustion_t'],
         net_abatement_GWP100_t=pm['avoided_GWP100_t']+delivered_factor*b*G-b*LEAK,
         net_abatement_GWP20_t=pm['avoided_GWP20_t']+delivered_factor*b*acc.EF['GWP20']['gas']-b*.025*.072*79.7,
         objective_saving_eur=ref_i['objective_eur']-info['objective_eur'],
         ets_saving_eur=ref_i['ets_eur']-info['ets_eur'],
         system_net_value_saving_ex_ets_eur=ref_i['net_welfare_cost_ex_ets_eur']-info['net_welfare_cost_ex_ets_eur'],
         system_net_value_saving_ex_ets_ex_eens_eur=ref_i['net_value_cost_ex_ets_ex_eens_eur']-info['net_value_cost_ex_ets_ex_eens_eur'],
         system_resource_cost_saving_ex_ets_eur=ref_i['resource_cost_ex_ets_eur']-info['resource_cost_ex_ets_eur'],
         market_electricity_value_eur=float((.4*q*a['nodal_dual']).sum()) if power else 0.,
         market_value_at_reference_prices_eur=float((.4*q*ref_a['nodal_dual']).sum()) if power else 0.,
         market_load_cost_eur=float(((-delta+ref_delta)*a['nodal_dual']).sum()) if not power else 0.,
         delta_EENS_MWh=pm['delta_EENS_MWh'],solve_s=info['solve_s'])
    for k,v in pm.items():
        if k.startswith('balance_') or k.startswith('delta_fuel_'):row[k]=v
    for k in info['objective_parts']:
        row[f'cost_saving_{k}_eur']=ref_i['objective_parts'][k]-info['objective_parts'][k]
    return row

def run_month(task):
    family,year,weather,month=task
    name=f'{family}_{year}_WS{weather:02d}_M{month+1:02d}'
    p=HERE/'results/monthly'/f'{name}.json'
    if p.is_file():return dict(name=name,cached=True)
    t=time.time();d=r39.load_merged_input(year,weather)
    anc=anchors(year,weather,family=='linked')
    if family=='linked':d['external_price']=import_price(year)
    s,e=lp.MONTH_BOUNDS[month]
    shape=r39.hourly_shape_for_zones(d['zones'],weather)[s:e]
    maps=r41.build_raw_country_maps(year)
    qf=shape*r39.country_twh_to_zone_mw(maps['Fleet'],year)
    qc=shape*r39.country_twh_to_zone_mw(maps['Central'],year)
    w=(year-2028)/7
    rm={c:maps['Fleet'][c]+w*(maps['Central_2035'][c]-maps['Fleet'][c]) for c in maps['Fleet']}
    qr=shape*r39.country_twh_to_zone_mw(rm,year)
    dm=lp.slice_month_data(d,s,e,anc[month],anc[month+1])
    eng=lp.WarmDispatchEngine(dm,year,threads=1)
    zero=np.zeros_like(qf)
    a0,i0=solve(eng,zero);ref0=(a0,i0,zero)
    rows=[]
    if family=='linked':
        states=[('Central_gate',qc,zero,ref0)]
    else:
        ar,ir=solve(eng,-.4*qf);refr=(ar,ir,-.4*qf)
        states=[('Fleet',qf,-.4*qf,refr),('Central_gate',qc,zero,ref0),
                ('Ramp_gate',qr,-.4*qf,refr),('Central_gross',qc/.85,zero,ref0),
                ('Ramp_gross',qf+(qr-qf)/.85,-.4*qf,refr)]
    # Full requested heat scenarios; 12/15% refers to raw biogas burned at eta=0.9.
    modes=[('legacy',0.,K,.03*K),('self12',.108,K*.88,.03*K*.88),
           ('self15',.135,K*.85,.03*K*.85),('hp12',.108,K,.03*K+.108/3),
           ('hp15',.135,K,.03*K+.135/3)] if family=='heat_econ' else [('legacy',0.,K,.03*K)]
    cache={}
    for port,q,ret,ref in states:
        dd=ret+.4*q
        if np.max(np.abs(dd))<1e-9:st=(a0,i0)
        else:st=solve(eng,dd)
        rows.append(paired(port+'_power',port,'power',q,dd,ref,st,0.,0.))
        for mode,h,k,load in modes:
            dd=ret-load*q
            key=hashlib.sha256(dd.tobytes()).hexdigest()
            if key in cache:st=cache[key]
            else:
                st=solve(eng,dd)
                # Keep only duplicate candidates (2028 Ramp=Fleet); release most arrays.
                if year==2028 and port=='Fleet':cache[key]=st
            rows.append(paired(port+'_'+mode,port,mode,q,dd,ref,st,h,k))
    out=dict(utc=now(),family=family,year=year,weather=weather,month=month+1,hours=e-s,
             external_price=float(d.get('external_price',100)),elapsed_s=time.time()-t,
             rows=rows,reference_objective=i0,successful=True)
    dump(p,out)
    print(json.dumps(dict(done=name,seconds=round(time.time()-t,1),rows=len(rows))),flush=True)
    del eng,d,dm;gc.collect()
    return dict(name=name,seconds=time.time()-t,rows=len(rows))

def run_anchor(task):
    y,w=task;t=time.time();anchors(y,w,True)
    return dict(year=y,weather=w,seconds=time.time()-t)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--family',choices=['anchors','heat_econ','linked'],required=True)
    ap.add_argument('--workers',type=int,default=24);ap.add_argument('--years',nargs='+',type=int,default=YEARS)
    ap.add_argument('--weathers',nargs='+',type=int);ap.add_argument('--months',nargs='+',type=int,default=list(range(1,13)))
    a=ap.parse_args();ws=a.weathers or (REP_WEATHERS if a.family=='heat_econ' else list(range(1,37)))
    ys=a.years if a.family=='heat_econ' else [2035]
    tasks=[(y,w) for y in ys for w in ws] if a.family=='anchors' else [(a.family,y,w,m-1) for y in ys for w in ws for m in a.months]
    dump(HERE/f'qa/launch_{a.family}.json',dict(utc=now(),args=vars(a),tasks=len(tasks),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    fn=run_anchor if a.family=='anchors' else run_month
    fails=[];count=0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fut={pool.submit(fn,t):t for t in tasks}
        for f in as_completed(fut):
            count+=1
            try:
                r=f.result();print(json.dumps(dict(progress=f'{count}/{len(tasks)}',result=r)),flush=True)
            except Exception:
                err=dict(task=fut[f],error=traceback.format_exc());fails.append(err);print(json.dumps(err),flush=True)
    dump(HERE/f'qa/completion_{a.family}.json',dict(utc=now(),tasks=len(tasks),failures=fails,successful=not fails))
    if fails:raise SystemExit(1)
if __name__=='__main__':main()
