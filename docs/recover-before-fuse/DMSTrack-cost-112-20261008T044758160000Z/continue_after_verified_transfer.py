import pathlib,time,subprocess,json,hashlib,datetime
stage=pathlib.Path(__file__).parent;root=pathlib.Path('/home/lbin/Desktop/rbf-native-public-methods/DMSTrack-native-cost-20261008T044758160000Z');zip_path=stage/'no_fusion_keep_all.zip';start=time.monotonic()
assert not (stage/'post-transfer-controller-started.json').exists()
(stage/'post-transfer-controller-started.json').write_text(json.dumps({'pid':__import__('os').getpid(),'science_started':False}))
try:
 while not zip_path.exists() or zip_path.stat().st_size<6324129277:
  if time.monotonic()-start>86400:raise TimeoutError('input transfer observation expired; original transfer untouched')
  if zip_path.exists():assert zip_path.stat().st_size<=6324129277
  time.sleep(30)
 assert zip_path.stat().st_size==6324129277
 assert (stage/'offline-restored-environment-admission.json').is_file()
 assert (stage/'current-runtime-all9775-SHA-requalification.json').is_file()
 assert (stage/'restored-author-source-full-SHA-admission.json').is_file()
 with (stage/'restore-remaining-inputs.log').open('x') as log:subprocess.run(['python3',str(stage/'restore_remaining_inputs_after_source.py')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3600)
 assert json.loads((stage/'restored-inputs-full-SHA-admission.json').read_text())['all_original_source_features_assets_SHA_match']
 with (stage/'three-pairs-launch.log').open('x') as log:subprocess.run(['python3',str(root/'run_three_pairs.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
 (stage/'post-transfer-controller-completed.json').write_text(json.dumps({'three_pairs_finished':True,'independent_L40_acceptance_pending':True,'paper_accepted':False}))
except BaseException as e:
 (stage/'post-transfer-controller-failure.json').write_text(json.dumps({'type':type(e).__name__,'error':str(e),'partials_preserved':True,'automatic_retry':False}));raise
