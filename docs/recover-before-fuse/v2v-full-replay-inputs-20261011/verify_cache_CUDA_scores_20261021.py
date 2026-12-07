"""Torch-free numerical audit of a declared CUDA cache/scorer prefix scope."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

REFERENCE_SHA='cb86ff0ef14d78f75bc15de78683e7d2888310ae995e6447f70cbf41f15d0cf4'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(name,path,pin):
    assert sha(path)==pin
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def verify(base,plan):
    assert 'torch' not in sys.modules
    base=Path(base).absolute()
    ref=module('_original_float64',base/'independent/reference.py',REFERENCE_SHA)
    provenance=module('_original_native_model_digest',base/'independent/provenance.py',plan['provenance_sha256'])
    assert provenance.REFERENCE_SHA==REFERENCE_SHA
    checkpoint=base/'checkpoint/checkpoint.json'
    assert sha(checkpoint)==plan['checkpoint_sha256']
    ck=json.loads(checkpoint.read_text());weights_path=base/'checkpoint'/ck['weights']['path']
    assert sha(weights_path)==ck['weights']['sha256']
    weights=ref.weights(weights_path)
    assert provenance.model_digest(weights)==ck['model_sha256']
    assert ck['geometry_weight']==1. and ck['row_protocol']['process_noise']==.1
    expected={(s,d) for s in plan['sequences'] for d in (0,100000,200000)}
    checked=set();GPUs=set();rows=0;maximum_logits=maximum_probabilities=0.;reports=[]
    pins={str(checkpoint):sha(checkpoint),str(weights_path):sha(weights_path)}
    for rank in range(4):
        root=base/f'rank-{rank}';receipt_path=root/'receipt.json'
        receipt=json.loads(receipt_path.read_text());pins[str(receipt_path)]=sha(receipt_path)
        assert receipt['completed'] is True and receipt['rank']==rank
        assert receipt['seed']==2027 and receipt['split']=='official_test'
        assert receipt['branch_state_executed'] is False and receipt['full_cohort_forward_accepted'] is False
        assert receipt['checkpoint_sha256']==plan['checkpoint_sha256'] and receipt['model_sha256']==ck['model_sha256']
        assert receipt['TF32_matmul'] is receipt['TF32_cudnn'] is False and 'sm_80' in receipt['native_architectures']
        assert receipt['GPU_uuid'] in plan['expected_GPU_UUIDs'] and receipt['GPU_uuid'] not in GPUs
        GPUs.add(receipt['GPU_uuid'])
        assigned=sorted(plan['sequences'])[rank::4]
        assert receipt['assigned_sequences']==assigned and len(receipt['cases'])==len(assigned)*3
        assert sum(r['rows'] for r in receipt['cases'])>0, 'each physical GPU must score actual rows'
        for record in receipt['cases']:
            key=(record['sequence_id'],record['delay_us'])
            assert key in expected and key not in checked and key[0] in assigned
            checked.add(key)
            assert len(record['events'])==4 and sum(r['new_rows'] for r in record['events'])==record['rows']
            data=root/record['inputs']['path'];scores=root/record['scores']['path']
            assert data.parent==scores.parent==root
            assert sha(data)==record['inputs']['sha256'] and sha(scores)==record['scores']['sha256']
            pins[str(data)]=sha(data);pins[str(scores)]=sha(scores)
            with np.load(data,allow_pickle=False) as archive:
                assert set(archive.files)=={'features','mean','covariance','source','information_us','arrival_us',
                                           'state_us','contexts','lengths','decision_us'}
                a={k:archive[k] for k in archive.files}
            assert a['features'].shape==(record['rows'],203)
            assert a['mean'].shape==(record['rows'],9) and a['covariance'].shape==(record['rows'],9,9)
            local_rows=0
            with scores.open() as stream:
                for start in range(0,record['rows'],64):
                    indices=np.arange(start,min(start+64,record['rows']),dtype=np.int64)
                    for i,expected_logits in zip(indices,ref.reference(weights,a,indices)):
                        row=json.loads(next(stream));length=int(a['lengths'][i])
                        assert row['row']==int(i) and row['context_indices']==a['contexts'][i,:length].tolist()
                        assert 1<=length<=9 and row['context_indices'][-1]==int(i)
                        assert np.all(a['arrival_us'][a['contexts'][i,:length]]<=a['decision_us'][i])
                        actual=np.asarray(row['logits'],dtype=np.float64)
                        probabilities=np.asarray(row['actual_scorer_log_probabilities'],dtype=np.float64)
                        assert actual.shape==probabilities.shape==expected_logits.shape and np.isfinite(actual).all() and np.isfinite(probabilities).all()
                        assert np.allclose(actual,expected_logits,atol=1e-4,rtol=1e-4)
                        shifted=expected_logits-np.max(expected_logits)
                        expected_probabilities=shifted-np.log(np.exp(shifted).sum())
                        assert np.allclose(probabilities,expected_probabilities,atol=1e-4,rtol=1e-4)
                        maximum_logits=max(maximum_logits,float(np.max(np.abs(actual-expected_logits))))
                        maximum_probabilities=max(maximum_probabilities,float(np.max(np.abs(probabilities-expected_probabilities))))
                        local_rows+=1;rows+=1
                assert not stream.read().strip() and local_rows==record['rows']
            reports.append(dict(rank=rank,sequence_id=key[0],delay_us=key[1],rows=local_rows,
                                inputs_sha256=record['inputs']['sha256'],scores_sha256=record['scores']['sha256']))
    assert checked==expected and len(GPUs)==4
    assert all(sha(Path(path))==pin for path,pin in pins.items()) and 'torch' not in sys.modules
    return dict(seed=2027,split='official_test',cases=reports,sequences=9,delays=3,
                prefix_events_per_sequence_per_delay=4,prefix_events=108,rows=rows,
                max_absolute_logit_error=maximum_logits,max_absolute_log_probability_error=maximum_probabilities,
                atol=1e-4,rtol=1e-4,input_sha256=pins,reference_sha256=REFERENCE_SHA,
                Torch_imported=False,actual_CUDA_cache_scorer_prefix_numeric_pass=True,
                raw_feature_or_parent_support_independent_acceptance=False,
                full_cohort_forward_accepted=False,branch_state_accepted=False,scientific_acceptance=False)


if __name__=='__main__':
    base=Path(sys.argv[1]);plan=json.loads((base/'plan.json').read_text())
    try:
        value=verify(base,plan)
        with (base/'independent-prefix-scorer-result.json').open('x') as stream:
            json.dump(value,stream,indent=2);stream.write('\n')
        print(json.dumps({k:v for k,v in value.items() if k not in ('cases','input_sha256')}))
    except BaseException as error:
        with (base/'independent-prefix-scorer-failure.json').open('x') as stream:
            json.dump(dict(error_type=type(error).__name__,error=str(error),scientific_acceptance=False),stream,indent=2)
        raise
