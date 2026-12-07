"""Validate an unchanged report subset under its actual source family.

Run one family per fresh interpreter. This is a local collector component, not
a transport receipt, a terminal-task collector, or complete46 admission.
"""
from pathlib import Path
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import sys

HERE=Path(__file__).resolve().parent
FAMILIES={
    'restored112_payload_cache':{
        'source':HERE.parents[1]/'teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate/restored112-numeric-storage-preparation/entry',
        'manifest_sha256':'22264083779326a8f55960c5f202b7af75efaf48d1a81dc31b6ff73975a675b9',
        'driver_sha256':'300276af188ba8d0e2647ab09d0be67920915740fd22a08baee3deb48b9e2dfd',
        'joiner_sha256':'19e395829a9490c5215bbac939502be1ccf43876cc12587530427556d2ab6a28',
    },
    'a100_payload_cache':{
        'source':HERE.parents[1]/'teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate/a100-full46-payload-cache-preparation-20261028/entry',
        'manifest_sha256':'af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4',
        'driver_sha256':'9e54e2288ddf5148ae8cf8008e3f90c891332e5a6ccc2d83f74fb8412c4feab3',
        'joiner_sha256':'19e395829a9490c5215bbac939502be1ccf43876cc12587530427556d2ab6a28',
    },
    '3090_jumps_once':{
        'source':HERE/'entry',
        'manifest_sha256':'235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120',
        'driver_sha256':'e019b98fb2f3b07deef6754b94c3cd496b9e9be08b27b355fe8ac4af6cbfa085',
        'joiner_sha256':'0f26f4085759bd3bb056df6d99724397b8b84741e0fd8f09acd9ab83da1b056e',
    },
}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ordinary(path):
    path=Path(path).absolute()
    assert not any(p.is_symlink() for p in (path,*path.parents))
    return path
def is_report_loop(node):
    return isinstance(node,ast.For) and isinstance(node.iter,ast.Name) and node.iter.id=='reports' and isinstance(node.target,ast.Name) and node.target.id=='r'

def source_worker(protocol,records_path,records_sha,output):
    pin=FAMILIES[protocol];root=ordinary(pin['source'])
    manifest=root/'candidate-input-manifest.json';driver=root/'run_mixed_teacher_numeric.py';joiner=root/'join_mixed_teacher_numeric.py'
    assert sha(manifest)==pin['manifest_sha256'] and sha(driver)==pin['driver_sha256'] and sha(joiner)==pin['joiner_sha256']
    records_path=ordinary(records_path);assert sha(records_path)==records_sha
    records=json.loads(records_path.read_bytes());assert isinstance(records,list)
    if protocol=='restored112_payload_cache':assert all(r['sequence_id']=='0087' for r in records)
    elif protocol=='3090_jumps_once':assert all(r['sequence_id']!='0087' for r in records)
    sys.path.insert(0,str(root))
    spec=importlib.util.spec_from_file_location('_actual_family_joiner',joiner);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    data=module.read_manifest(manifest,pin['manifest_sha256'])
    function=next(n for n in ast.parse(joiner.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='join')
    loop=next(n for n in function.body if is_report_loop(n));assert sum(isinstance(n,ast.Assert) for n in ast.walk(loop))==30
    derived=copy.deepcopy(function);derived.name='source_subset_only'
    at=next(i for i,n in enumerate(derived.body) if is_report_loop(n));derived.body=derived.body[:at+1]
    derived.body[0]=ast.parse('assert len(data["rows"])==46 and 0<len(reports)<=46').body[0]
    derived.body+=ast.parse('return {"sequences":sorted(seen),"labels":labels,"producer_counts":source_counts,"common_factor_reference":reference,"source_group_only":True,"full46_accepted":False}').body
    assert ast.dump(loop,include_attributes=False)==ast.dump(next(n for n in derived.body if is_report_loop(n)),include_attributes=False)
    ns=dict(vars(module));exec(compile(ast.fix_missing_locations(ast.Module(body=[derived],type_ignores=[])),'<unchanged-source-subset-loop>','exec',optimize=0),ns)
    reports=[]
    for record in records:
        p=ordinary(record['path']);assert sha(p)==record['sha256']
        report=json.loads(p.read_bytes());assert report['sequence_id']==record['sequence_id']
        assert report['manifest_sha256']==pin['manifest_sha256'] and report['driver_sha256']==pin['driver_sha256']
        reports.append(report)
    subset=ns['source_subset_only'](reports,data,pin['manifest_sha256']) if reports else None
    assert sha(records_path)==records_sha and all(sha(ordinary(r['path']))==r['sha256'] for r in records)
    proof=dict(protocol=protocol,source_path=str(root),manifest_sha256=pin['manifest_sha256'],
        driver_sha256=pin['driver_sha256'],joiner_sha256=pin['joiner_sha256'],
        all_original_per_report_assertions_preserved=30,source_loop_AST_sha256=hashlib.sha256(ast.dump(loop,include_attributes=False).encode()).hexdigest(),
        records_sha256=records_sha,source_manifest_validated=True,subset=subset,
        report_headers_rewritten=False,numeric_reexecution=False,transport_receipt_validated=False,
        task_terminal_state_validated=False,full46_accepted=False,priority_training_admitted=False)
    with ordinary(output).open('x') as f:json.dump(proof,f,indent=2,allow_nan=False);f.write('\n')
    return proof

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',choices=tuple(FAMILIES),required=True)
    ap.add_argument('--records',type=Path,required=True);ap.add_argument('--records-sha256',required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();assert not sys.flags.optimize
    result=source_worker(args.protocol,args.records,args.records_sha256,args.output)
    print(json.dumps({'protocol':args.protocol,'checked_reports':len(result['subset']['sequences']) if result['subset'] else 0,'numeric_reexecution':False}))

if __name__=='__main__':main()
