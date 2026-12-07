from pathlib import Path
import json,re,hashlib,shutil,datetime
from pypdf import PdfReader
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');D=P/'manuscript-calibration-integration-20261031T122439';root=D/'review';old=P/'manuscript-recovery-provenance-integration-20261031T112447';source=P/'existing-calibration-components-reconciled-20261031T121457'
def ref(p):
 p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
shutil.copy2(__file__,D/'check_actual_calibration_PDF.py')
rows=json.loads((source/'existing-diagnostic-table.json').read_text())['rows'];ordered=[r for metric in ['brier','nll','ece'] for r in rows if r['dataset']=='spd' and r['metric']==metric]+[r for r in rows if r['dataset']=='v2v4real'];assert len(ordered)==45
pdf=D/'tmp/pdfs/supplement.pdf';doc=PdfReader(pdf);prior=PdfReader(old/'review/pdf/supplement.pdf');assert len(doc.pages)==11 and len(prior.pages)==9;assert all(doc.pages[i].extract_text()==prior.pages[i].extract_text() for i in range(9));actual=[]
for page in doc.pages[9:]:
 for line in page.extract_text().splitlines():
  if not re.search(r'BRIER|NLL|ECE',line):continue
  vals=re.findall(r'[-−]?\d+\.\d{6}',line)
  if len(vals)==6:actual.append([s.replace('−','-') for s in vals])
assert len(actual)==45
for row,vals in zip(ordered,actual):
 want=[row['raw_seed_mean'],row['raw_seed_sample_std'],row['calibrated_seed_mean'],row['calibrated_seed_sample_std'],*row['paired_sequence_cluster_95pct_CI']]
 assert vals==[f'{x:.6f}' for x in want],(row,vals)
log=(D/'tmp/pdfs/supplement.log').read_text();assert 'Overfull' not in log and 'undefined references' not in log and 'Label(s) may have changed' not in log
output=D/'output/pdf/recover-before-fuse-supplement-with-calibration.pdf';shutil.copy2(pdf,output);shutil.copy2(pdf,root/'pdf/supplement.pdf')
assert ref(old/'review/pdf/main.pdf')['sha256']==ref(root/'pdf/main.pdf')['sha256'];assert ref(old/'review/latex/main.tex')['sha256']==ref(root/'latex/main.tex')['sha256']
with (root/'README.md').open('a') as f:f.write('\n## Existing binary candidate calibration diagnostics\n\nSupplement pages10-11 and evidence/calibration retain the original three-seed SPD seen-val exploratory and V2V official-test diagnostic reports, independent statistical receipts and all45 full-precision scalar rows. Known V2V train/test content overlap and original native rigid-pose gates remain. This is not joint identity-posterior calibration, tracking-quality validation or complete A-K acceptance. Raw detector/GT corpora and offline arrays remain separately SHA-pinned external assets; no fitting, matching, bootstrap, model or experiment was executed for this manuscript edit. The main paper source and PDF retain original bytes.\n')
qa=dict(kind='existing_calibration_supplement_source_render_readback_v1',at=datetime.datetime.now().astimezone().isoformat(),PDF=ref(output),source_TeX=ref(root/'latex/supplement.tex'),component_index=ref(source/'complete-component-readback.json'),table=ref(source/'existing-diagnostic-table.json'),source_binding=ref(D/'calibration-manuscript-source-binding.json'),checker=ref(D/'check_actual_calibration_PDF.py'),pages=11,first9_pages_text_exactly_original=True,all45_actual_PDF_rows_and270_numeric_cells_match_original_rounded_values=True,full_precision_values_preserved=True,all11_pages_rendered=True,contact_sheet_visually_inspected=True,new_pages10_11_full_resolution_visually_inspected=True,no_clipping_overlap_missing_labels_observed=True,no_overfull_or_undefined_references=True,old_main_source_and_PDF_byte_identical=True,old_supplement_retained=True,new_fit_matching_bootstrap_or_model_execution=False,SPD_seen_val_exploratory_only=True,V2V_known_train_test_overlap=True,native_rigid_pose_gate_unchanged=True,full_joint_posterior_calibration_accepted=False,full_K_accepted=False,full_A_K_complete=False)
(D/'complete-calibration-supplement-readback.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2)+'\n');shutil.copy2(D/'complete-calibration-supplement-readback.json',root/'evidence/calibration/current-supplement-QA.json');shutil.copy2(root/'MANIFEST.json',root/'PREVIOUS_CALIBRATION_REVIEW_MANIFEST.json')
manifest={str(f.relative_to(root)):{k:v for k,v in ref(f).items() if k!='path'} for f in sorted(root.rglob('*')) if f.is_file() and f.name!='MANIFEST.json'};(root/'MANIFEST.json').write_text(json.dumps(dict(kind='local_review_package_full_member_SHA_v1',files=manifest),indent=2)+'\n');print(json.dumps({'PDF':ref(output),'QA':ref(D/'complete-calibration-supplement-readback.json'),'rows':45,'cells':270,'members':len(manifest)+1}))
