"""Reject missing or altered provenance before admitting report coverage."""
def validate(report, *, old_report, old_task, optimized_sha):
    assert report['all_five_independent_oracles_returned'] is True
    fresh=report['fresh_state']
    assert fresh['atol']==fresh['rtol']==1e-8
    assert fresh['stored_states_and_chosen_outputs_checked'] is True
    if 'reused_complete_report_from' in report:
        assert report['reused_complete_report_from']==old_task
        assert old_report is not None and old_report['all_five_frozen_oracles_returned'] is True
        assert {k:v for k,v in report.items() if k not in ('reused_complete_report_from','all_five_independent_oracles_returned')}==old_report
    else:
        assert report['all_five_frozen_oracles_returned'] is False
        assert report['optimized_fresh_source_sha256']==optimized_sha
