"""Audit stored concentration versus raw intensity for every matched session."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raw-root',type=Path,required=True)
args=parser.parse_args()
root=args.raw_root.resolve()
files=sorted((root/'MATLAB_Concentrations').glob('*_concentrations.mat'))
report={'criterion':'Per channel HbO/HbR is an affine function of same-time log Wavelength1/Wavelength2; relative RMS residual <=1e-8. No temporal shifts, filtering or smoothing in reconstruction.',
        'tolerance':1e-8,'purpose':'Read-only signal lineage audit; no classifier training, no manuscript-result alteration.',
        'sessions':[],'missing_raw':[],'errors':[]}
start=time.perf_counter()
with threadpool_limits(limits=1):
 for index,p in enumerate(files):
  name=p.name.removesuffix('_concentrations.mat');raw=root/'MATLAB_Raw'/(name+'_raw.mat')
  if not raw.is_file():report['missing_raw'].append(name);continue
  try:
   c=loadmat(p,variable_names=['HbO','HbR','Frequency','Time'],simplify_cells=True)
   r=loadmat(raw,variable_names=['Wavelength1','Wavelength2','Frequency','Time'],simplify_cells=True)
   a=np.asarray(r['Wavelength1'],dtype=np.float64);b=np.asarray(r['Wavelength2'],dtype=np.float64)
   h=np.stack([c['HbO'],c['HbR']],axis=-1).astype(np.float64)
   assert a.shape==b.shape==h.shape[:2] and a.ndim==2
   assert np.all(a>0) and np.all(b>0) and np.isfinite(h).all()
   assert np.array_equal(np.asarray(c['Time']),np.asarray(r['Time']))
   residuals=[];coefficients=[]
   for channel in range(a.shape[1]):
    x=np.column_stack([np.log(a[:,channel]),np.log(b[:,channel]),np.ones(a.shape[0])])
    coef=np.linalg.lstsq(x,h[:,channel,:],rcond=None)[0]
    residual=h[:,channel,:]-x@coef
    scale=np.sqrt(np.mean((h[:,channel,:]-h[:,channel,:].mean(0))**2,axis=0))
    residuals.append((np.sqrt(np.mean(residual**2,axis=0))/np.maximum(scale,1e-30)).tolist())
    coefficients.append(coef[:2].tolist())
   relative=np.asarray(residuals)
   report['sessions'].append({'session':name,'samples':a.shape[0],'channels':a.shape[1],
    'frequency_hz':float(np.asarray(c['Frequency']).squeeze()),
    'max_relative_rms_residual':float(np.max(relative)),
    'all_channel_chromophore_pairs_pass':bool(np.all(relative<=1e-8)),
    'relative_rms_residual_by_channel':residuals,
    'first_channel_log_intensity_coefficients':coefficients[0],
    'same_raw_concentration_times':True})
   if (index+1)%25==0:print(f'Checked {index+1}/{len(files)} sessions',file=__import__('sys').stderr,flush=True)
  except Exception as e:report['errors'].append({'session':name,'error':repr(e)})
report['concentration_files']=len(files)
report['matched_sessions_checked']=len(report['sessions'])
report['passing_sessions']=sum(s['all_channel_chromophore_pairs_pass'] for s in report['sessions'])
report['max_relative_rms_residual']=max((s['max_relative_rms_residual'] for s in report['sessions']),default=None)
report['wall_seconds']=time.perf_counter()-start
report['limit']='Does not establish acquisition-device analog/digital filters before the released raw intensity arrays; does not qualify anti-alias protection for later 2Hz resampling.'
print(json.dumps(report))
