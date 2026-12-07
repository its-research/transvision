"""Keep frozen per-value tolerance separate from cross-platform report diagnostics.

The caller must first save the complete returned frozen report. Runtime numeric
checks stay inside the original oracle. max_abs_error is a diagnostic aggregate,
not an additional exact cross-platform acceptance criterion. On the same-host
baseline/candidate pair it remains part of the exact comparison.
"""
import math


def differences(actual, historical):
    return {key:dict(actual=actual.get(key),historical=historical.get(key))
            for key in sorted(set(actual)|set(historical))
            if actual.get(key)!=historical.get(key)}


def validate_historical_summary(actual, historical):
    assert actual['atol']==historical['atol']==1e-8
    assert actual['rtol']==historical['rtol']==1e-8
    assert actual['events']==historical['events']==20
    assert actual['labels']==historical['labels']==17307
    assert math.isfinite(actual['max_abs_error']) and actual['max_abs_error']>=0
    allowed={'elapsed_seconds','max_abs_error'}
    found=differences(actual,historical)
    assert set(found)<=allowed,('historical semantic summary differs',found)
    assert {k:v for k,v in actual.items() if k not in allowed}=={
        k:v for k,v in historical.items() if k not in allowed}
    return dict(differing_fields=found,
        exact_non_diagnostic_summary_equal=True,
        diagnostic_fields_not_extra_acceptance_thresholds=sorted(allowed),
        per_value_ATOL_RTOL=[1e-8,1e-8],
        frozen_verifier_must_return_before_this_check=True,
        same_host_candidate_must_still_match_all_baseline_fields_except_elapsed=True)
