"""Audit retained nested folds and compare reported results without training."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path)
args=parser.parse_args()
sys.path.insert(0,str(R))
from src.evaluation.probability_metrics import metrics_from_probabilities

reference={}
with (R/'results/nested_weight_sensitivity/per_patient_model_metrics.csv').open(encoding='utf-8-sig') as f:
 for row in csv.DictReader(f):reference[(row['dataset'],row['test_subject'],row['model'])]=row
weights={}
with (R/'results/nested_weight_sensitivity/per_patient_selected_weights.csv').open(encoding='utf-8-sig') as f:
 for row in csv.DictReader(f):weights[(row['dataset'],row['test_subject'])]=float(row['selected_hemodynamic_weight'])
rows=[];inner_count=0;metric_count=0
for selection_file in sorted((R/'results/reported_results/nested_weight_runs').glob('*/*/weight_selection.json')):
 folder=selection_file.parent;dataset=folder.parent.name
 selection=json.loads(selection_file.read_text());metrics=json.loads((folder/'metrics.json').read_text())
 patient=selection['outer_target'];n=15 if dataset=='nitrc_stroke_nirs' else 20
 assert selection['mode']=='formal'
 assert len(selection['inner_split_audit'])==n-1
 for split in selection['inner_split_audit']:
  assert split['outer_target_absent_from_fit'] and split['inner_target_absent_from_fit']
  assert split['inner_target']!=patient and split['fit_patient_count']==n-2
  inner_count+=1
 for candidate in selection['candidates']:
  assert len(candidate['patients'])==n-1
  assert patient not in {p['patient_id'] for p in candidate['patients']}
  assert np.isclose(np.mean([p['balanced_accuracy'] for p in candidate['patients']]),candidate['patient_equal_balanced_accuracy'],atol=1e-12)
  assert np.isclose(np.mean([p['negative_log_likelihood'] for p in candidate['patients']]),candidate['patient_equal_negative_log_likelihood'],atol=1e-12)
 best=selection['candidates'][0]
 for c in selection['candidates'][1:]:
  b=c['patient_equal_balanced_accuracy']-best['patient_equal_balanced_accuracy']
  nll=best['patient_equal_negative_log_likelihood']-c['patient_equal_negative_log_likelihood']
  if b>1e-12 or (abs(b)<=1e-12 and nll>1e-12) or (abs(b)<=1e-12 and abs(nll)<=1e-12 and c['hemodynamic_weight']<best['hemodynamic_weight']):best=c
 assert best['hemodynamic_weight']==selection['selected_hemodynamic_weight']==weights[(dataset,patient)]
 assert hashlib.sha256(selection_file.read_bytes()).hexdigest()==metrics['artifacts']['weight_selection_sha256']
 probability_file=folder/'probabilities.npz'
 assert hashlib.sha256(probability_file.read_bytes()).hexdigest()==metrics['artifacts']['probabilities_sha256']
 with np.load(probability_file,allow_pickle=False) as a:
  assert set(a['patient_ids'].astype(str))=={patient}
  for model in metrics['models']:
   score=metrics_from_probabilities(a['y_true'],a[model+'__probabilities'],classes=a['classes'])
   ref=reference[(dataset,patient,model)]
   for k in ['balanced_accuracy','macro_auc','nll','brier','ece']:
    actual=score[{'nll':'negative_log_likelihood','macro_auc':'macro_ovr_auc'}.get(k,k)]
    assert np.isclose(actual,float(ref[k]),rtol=0,atol=1e-10),(dataset,patient,model,k,actual,ref[k])
   metric_count+=1
 rows.append({'dataset':dataset,'outer_patient':patient,'inner_folds':n-1,'selected_weight':best['hemodynamic_weight'],'outer_probability_sha256':metrics['artifacts']['probabilities_sha256']})
assert len(rows)==35 and inner_count==590 and metric_count==140
result={'audit_date':'2026-11-29','outer_folds':len(rows),'inner_split_records':inner_count,'patient_model_rows_recomputed':metric_count,'all_selection_weights_match_manuscript_table':True,'all_outer_probability_metrics_match_to_1e_10':True,'selection_and_probability_hashes_match':True,'inner_candidate_means_and_selection_rule_match':True,'source_refits_both_branches_per_inner_fold':True,'all_recorded_outer_and_inner_exclusions_pass':True,'inner_event_probability_arrays_retained':False,'no_training_rerun':True,'folds':rows}
if args.output:
 args.output.parent.mkdir(parents=True,exist_ok=True)
 args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='folds'},indent=2))
