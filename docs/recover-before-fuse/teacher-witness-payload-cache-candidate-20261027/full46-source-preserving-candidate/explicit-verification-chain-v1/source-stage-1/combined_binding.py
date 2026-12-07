TASK='75f081a82a3a4d4eb115437c2e27e69c'
def validate_combined_source(source, plan, gate):
    assert gate['task_id'] == TASK and gate['registered_Linux_reports_and_output_provenance_verified'] is True
    assert gate['events'] == 8 and gate['full46_teacher_accepted'] is False and (gate['priority_training_admitted'] is False)
    spec = plan['combined_storage_gate']
    record = source['combined_storage_optimization']
    assert record['source_binding_sha256'] == spec['source_binding_sha256']
    assert record['changed_sources'] == spec['changed_sources']
    assert record['original_runtime_bootstrap_sha256'] == spec['original_runtime_bootstrap_sha256']
    result = record['gate']
    assert result['paired_prefix_passed'] is True and result['full46_teacher_accepted'] is False
    assert result['source_binding_sha256'] == spec['source_binding_sha256']
    for field, name in [('paired_parity_sha256', 'paired-parity.json'), ('independent_targets_sha256', 'independent-targets.json')]:
        assert result[field] == gate['members']['combined-storage-admission/' + name]['sha256']
    return True
