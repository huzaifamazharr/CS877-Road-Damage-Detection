"""Regenerate manuscript tables and figures from archived evidence, without training/GPU."""
from pathlib import Path
import json, hashlib, statistics as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
G=R/'generated'; G.mkdir(exist_ok=True)
D=R/'raw/dataset/evidence'
H=R/'raw/primary/holdout'; A=R/'raw/primary/archives'
E=R/'raw/exploratory/analysis'
names=['D00','D10','D20','D40']; variants=['baseline','custom']; seeds=[0,42,123]
metric_keys=['metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)']
metrics=['Precision','Recall','mAP50','mAP50–95']
def j(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for name,digest in j(R/'raw/repo_payload_sha256.json').items():
 assert sha(R/name)==digest, name
def mean_sd(x): return st.mean(x),st.stdev(x)
def f(x): return f'{x:.2f}'
def ms(x): a,b=mean_sd(x); return f'{a:.2f} ± {b:.2f}'
def write(name, cols, rows):
 pd.DataFrame(rows,columns=cols).to_csv(G/name,index=False)
 return rows
def calc_metrics(path):
 # Match pinned 8.4.219 convention: stable confidence ordering, 101-point envelope,
 # precision/recall at smoothed macro F1 optimum. No inference or relabeling.
 with np.load(path,allow_pickle=False) as d:
  tp,conf,pred,target=(d[k] for k in ('tp','conf','pred_cls','target_cls'))
  x=np.linspace(0,1,1000); ap=np.zeros((4,10)); pc=np.zeros((4,1000)); rc=pc.copy()
  for k in range(4):
   ids=np.flatnonzero(pred==k); ids=ids[np.argsort(-conf[ids],kind='stable')]
   n=np.count_nonzero(target==k); ranks=np.arange(1,len(ids)+1)
   for i in range(10):
    hits=tp[ids,i].cumsum()
    rec=hits/n; prec=hits/ranks
    envelope=np.maximum.accumulate(np.r_[0,prec[::-1],1])[::-1]
    ap[k,i]=np.r_[envelope[1:-1],0][np.searchsorted(rec,np.linspace(0,1,101))].mean()
    if i==0:
     rc[k]=np.interp(-x,-conf[ids],rec,left=0)
     pc[k]=np.interp(-x,-conf[ids],prec,left=1)
  curve=(2*pc*rc/(pc+rc+1e-16)).mean(axis=0); width=101
  idx=np.convolve(np.pad(curve,(50,50),mode='edge'),np.ones(width)/width,mode='valid').argmax()
  return np.column_stack([pc[:,idx],rc[:,idx],ap[:,0],ap.mean(axis=1)])
p=D/'final_manifest.csv'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='5315b5fa2bccdbbbaf2f124c1b5b2d15bf9cb01cc2bf48e20616bf53c9fb24d8'
df=pd.read_csv(p); assert len(df)==12000 and df.image_sha256.nunique()==12000
assert df.groupby('group').split.nunique().max()==1
splits=[]
for s in ['train','val','test']:
 d=df[df.split==s]; counts=np.zeros(4,dtype=int)
 for x in d.box_counts:
  for k,v in json.loads(x).items(): counts[int(k)]+=v
 splits.append([s,len(d),int(d.is_negative.sum()),*counts,int(counts.sum())])
write('table_I_dataset.csv',['Count','Train','Val.','Test'],[[label,*[row[i] for row in splits]] for i,label in enumerate(['Images','Negative images','D00','D10','D20','D40','Boxes'],1)])
write('dataset_country_counts.csv',['Country','Train','Val','Test'],[[c,*[len(df[(df.country==c)&(df.split==s)]) for s in ['train','val','test']]] for c in sorted(df.country.unique())])
results={}; audit={}; class_stats={}; checks=[]
for v in variants:
 for s in seeds:
  name=f'{v}_seed{s}'; p=H/'test_runs'/name
  result=j(p/'test_result.json'); training=j(A/name/'run/training_audit.json')
  assert training['best_sha256']==result['checkpoint_sha256'] and training['optimizer_steps']==6575
  expected=np.array([[c[k] for k in metric_keys] for c in result['per_class']])
  actual=calc_metrics(p/'raw_matched_detections.npz')
  assert np.allclose(actual,expected,rtol=0,atol=1e-10),(name,actual,expected)
  assert np.allclose(actual.mean(0),[result['metrics'][k] for k in metric_keys],atol=1e-10,rtol=0)
  results[v,s]=actual.mean(0)*100; class_stats[v,s]=actual*100; audit[v,s]=training
  checks.append([name,float(np.max(np.abs(actual-expected))),result['checkpoint_sha256']])
write('metric_recomputation_check.csv',['Run','Max_abs_error_fraction','Selected_checkpoint_SHA256'],checks)
write('test_by_seed.csv',['Variant','Seed',*metrics],[[v,s,*results[v,s]] for v in variants for s in seeds])
agg=[]
for i,key in enumerate(metrics):
 b=[results['baseline',s][i] for s in seeds]; c=[results['custom',s][i] for s in seeds]
 agg.append([key,ms(b),ms(c),f(st.mean(c)-st.mean(b))])
write('table_II_heldout.csv',['Metric (%)','Baseline','Custom','Δ (pp)'],agg)
write('paired_deltas.csv',['Seed',*metrics],[[s,*(results['custom',s]-results['baseline',s])] for s in seeds])
def speed(v,s): return j(H/'test_runs'/f'{v}_seed{s}'/'test_result.json')['framework_speed_ms_per_image']['inference']
cost=[]
for label,fun in [('Parameters (M)',lambda v,s:audit[v,s]['parameters']/1e6),('Train time (min)',lambda v,s:audit[v,s]['elapsed_seconds']/60),('Peak reserved (GiB)',lambda v,s:audit[v,s]['peak_reserved_gib']),('Inference (ms/image)',speed)]:
 b=[fun('baseline',s) for s in seeds]; c=[fun('custom',s) for s in seeds]
 cost.append([label,f'{b[0]:.6f}' if label=='Parameters (M)' else ms(b),f'{c[0]:.6f}' if label=='Parameters (M)' else ms(c),f((st.mean(c)/st.mean(b)-1)*100)])
write('table_III_cost.csv',['Measure','Baseline','Custom','Δ (%)'],cost)
classes=[]
for k,n in enumerate(names):
 for i,label in [(2,'AP50'),(3,'AP50–95')]:
  b=[class_stats['baseline',s][k,i] for s in seeds]; c=[class_stats['custom',s][k,i] for s in seeds]
  classes.append([f'{n} {label}',ms(b),ms(c),f(st.mean(c)-st.mean(b))])
write('table_IV_class.csv',['Class/metric','Baseline','Custom','Δ (pp)'],classes)
fig,ax=plt.subplots(figsize=(3.32,2.32),layout='constrained')
y=np.arange(4); colors=['#166693','#dc782b']
for offset,i,color,label in [(-.18,2,colors[0],'AP50'),(.18,3,colors[1],'AP50–95')]:
 ds=np.array([class_stats['custom',s][:,i]-class_stats['baseline',s][:,i] for s in seeds])
 ax.barh(y+offset,ds.mean(0),height=.29,color=color,label=label)
 for srow in ds: ax.scatter(srow,y+offset,s=9,facecolors='white',edgecolors=color,linewidths=.65,zorder=3)
ax.axvline(0,color='#444',lw=.7); ax.set_yticks(y,names); ax.invert_yaxis(); ax.set_xlabel('Custom − baseline (percentage points)',fontsize=8)
ax.legend(loc='lower right',fontsize=7,frameon=False); ax.tick_params(labelsize=8); ax.grid(axis='x',alpha=.2)
fig.savefig(G/'fig1_class_deltas.png',dpi=350); plt.close(fig)
bud=[]
for v in variants:
 a=audit[v,0]; b=j(E/f'{v}_50_training_audit.json')
 for n,aa in [(25,a),(50,b)]:
  bud.append([v,n,*[f(aa['best_checkpoint_validation'][k]*100) for k in metric_keys],f(aa['elapsed_seconds']/60)])
write('table_V_budget.csv',['Measure','Base 25','Base 50','Cust. 25','Cust. 50'],[[label,*[row[i] for row in bud]] for i,label in enumerate(['P (%)','R (%)','AP50 (%)','AP50–95 (%)','Minutes'],2)])
fig,axes=plt.subplots(2,1,figsize=(3.32,3.85),sharex=True,layout='constrained')
for v,color in zip(variants,colors):
 for n,style in [(25,'--'),(50,'-')]:
  p=A/f'{v}_seed0'/'run/results.csv' if n==25 else E/f'{v}_50_results.csv'
  c=pd.read_csv(p); c.columns=c.columns.str.strip()
  for ax,k,l in zip(axes,metric_keys[2:],['Validation mAP50 (%)','Validation mAP50–95 (%)']):
   ax.plot(c.epoch,c[k]*100,style,color=color,lw=1.2,label=f'{v} {n}')
   ax.set_ylabel(l,fontsize=8);ax.tick_params(labelsize=8);ax.grid(alpha=.2)
axes[0].legend(fontsize=6.8,loc='lower right',ncol=2,frameon=False);axes[1].set_xlabel('Epoch',fontsize=8)
fig.savefig(G/'fig2_learning_curves.png',dpi=350);plt.close(fig)
# Phase 09 was a separate validation-only fine-tuning experiment.
C=R/'raw/phase09/continuation'; P=R/'raw/phase09/paired_validation'
paired=j(P/'paired_validation_summary.json'); cont=j(C/'continuation_summary.json')
proto=j(C/'continuation_protocol.json'); archive=j(C/'archive_manifest.json')
assert paired['status']=='PASS' and paired['validation_images']==1200 and paired['seed']==0
assert paired['test_evaluations']==cont['test_evaluations']==0 and not paired['training_performed']
assert not cont['optimizer_state_restored'] and cont['completed_additional_epochs']==50
assert proto['dataset_manifest_sha256']==sha(D/'final_manifest.csv')
assert proto['custom_module_sha256']==sha(R/'model/cs877_custom.py')
assert sha(C/'train_val_only.yaml')==sha(P/'train_val_only.yaml')
assert paired['checkpoint_sha256']['original']==proto['starting_checkpoint_sha256']==cont['starting_checkpoint_sha256']==j(E/'custom_50_training_audit.json')['best_sha256']
assert paired['checkpoint_sha256']['finetuned']==cont['best_checkpoint_sha256']==archive['run/weights/best.pt']
rows=[]
for label,key in zip(metrics,['precision','recall','mAP50','mAP50_95']):
 a=paired['metrics']['original_50ep'][key]*100
 b=paired['metrics']['finetuned_50plus50ep'][key]*100
 assert abs(b-a-paired['improvement_percentage_points'][key])<1e-10
 rows.append([label,f(a),f(b),f'{b-a:+.2f}'])
write('table_VI_finetune.csv',['Metric (%)','Original 50','50 + 50','Δ (pp)'],rows)
# Supplement only: printed per-class rows, rounded at source; not raw detection arrays.
class_rows=[]
for line in (P/'console_class_rows.txt').read_text().splitlines():
 if line.startswith('Original 50'): phase='original_50ep'
 elif line.startswith('Finetuned 50'): phase='finetuned_50plus50ep'
 elif line.startswith(tuple(names)):
  n,im,boxes,*vals=line.split()
  class_rows.append([phase,n,int(im),int(boxes),*map(float,vals)])
assert len(class_rows)==8
write('phase09_classwise_val.csv',['Checkpoint','Class','Images','Instances','Precision','Recall','mAP50','mAP50-95'],class_rows)
lit=pd.read_csv(R/'raw/literature_context.csv')
lit_rows=[]
for study,dd in lit.groupby('study',sort=False):
 b,c=dd.iloc[0],dd.iloc[1]
 lit_rows.append([study,c['variant'],f(b.AP50_pct)+' → '+f(c.AP50_pct),f(b.AP50_95_pct)+' → '+f(c.AP50_95_pct)])
write('table_VII_literature.csv',['Study','Variant','AP50 (%)','AP50–95 (%)'],lit_rows)
print('All 6 raw detection arrays reproduce precision, recall and AP; seven tables and two figures generated. Phase09 uses archived paired-validation aggregate metrics, not detection arrays.')
print(pd.read_csv(G/'table_II_heldout.csv').to_string(index=False));print(pd.read_csv(G/'table_IV_class.csv').to_string(index=False));print(pd.read_csv(G/'table_III_cost.csv').to_string(index=False))
# Additional numeric statements in manuscript prose, at full precision.
supp={'dataset_audit':j(D/'final_dataset_audit.json'),
      'training_protocol':j(A/'baseline_seed0/protocol.json'),
      'validation':{},'test_paired_mean_sd_pp':{},
      'primary_elapsed_hours':sum(a['elapsed_seconds'] for a in audit.values())/3600,
      'longer_budget':{},'relative_AP_gain_pct':{},'parameter_change_exact':audit['custom',0]['parameters']-audit['baseline',0]['parameters']}
for v in variants:
 supp['validation'][v]={k:{'mean_pct':mean_sd([audit[v,s]['best_checkpoint_validation'][k]*100 for s in seeds])[0],
                            'sample_sd_pp':mean_sd([audit[v,s]['best_checkpoint_validation'][k]*100 for s in seeds])[1]} for k in metric_keys}
 b=j(E/f'{v}_50_training_audit.json');a=audit[v,0]
 supp['longer_budget'][v]={'successful_steps':b['optimizer_steps'],'minutes_25':a['elapsed_seconds']/60,'minutes_50':b['elapsed_seconds']/60,
                           'delta_validation_pp':{k:(b['best_checkpoint_validation'][k]-a['best_checkpoint_validation'][k])*100 for k in metric_keys}}
for i,k in enumerate(metrics):
 delta=[float(results['custom',s][i]-results['baseline',s][i]) for s in seeds]
 supp['test_paired_mean_sd_pp'][k]={'mean_pp':st.mean(delta),'sample_sd_pp':st.stdev(delta),'seed_deltas_pp':delta}
 supp['relative_AP_gain_pct'][k]=100*st.mean(delta)/st.mean([float(results['baseline',s][i]) for s in seeds])
supp['longer_elapsed_hours']=sum(j(E/f'{v}_50_training_audit.json')['elapsed_seconds'] for v in variants)/3600
supp['longer_custom_minus_baseline_pp']={k:100*(j(E/'custom_50_training_audit.json')['best_checkpoint_validation'][k]-j(E/'baseline_50_training_audit.json')['best_checkpoint_validation'][k]) for k in metric_keys}
supp['phase09']={'paired_validation':paired,'elapsed_minutes':cont['elapsed_minutes'],'successful_optimizer_steps':cont['successful_optimizer_steps'],'optimizer_state_restored':cont['optimizer_state_restored'],'class_rows_rounded_console':class_rows}
(G/'prose_numeric_evidence.json').write_text(json.dumps(supp,indent=2)+'\n')
