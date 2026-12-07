"""Read source-bound child supervision records without claiming Docker evidence.

The caller must SHA-bind both registered records and independently validate the
actual supervisor/bootstrap source and Task identity. No numerical execution.
"""
import datetime
import math

DRIVER_SHA='5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103'
SUPERVISOR_SHA='6dd763ec75119df1544a9f9f85238258d03dafcfb5224a3aeedd2f3376973eca'

def instant(value):
    result=datetime.datetime.fromisoformat(value.replace('Z','+00:00'))
    assert result.tzinfo is not None
    return result

def validate(start,terminal,expected):
    assert start['kind']=='teacher_single_pass_supervised_child_start_v1'
    assert terminal['kind']=='teacher_single_pass_supervised_child_terminal_v1'
    for record in (start,terminal):
        assert record['sequence_id']==expected['sequence_id']
        assert record['actual_driver_SHA256']==expected['driver_SHA256']==DRIVER_SHA
        assert record['supervisor_SHA256']==expected['supervisor_SHA256']==SUPERVISOR_SHA
        assert record['automatic_retry'] is False
        assert type(record['pid']) is int and record['pid']>0
    assert start['pid']==terminal['pid']
    assert start['spawn_requested_at']==terminal['spawn_requested_at']
    lower=instant(start['spawn_requested_at']);upper=instant(start['child_observed_at'])
    end=instant(terminal['supervisor_finished_observing_at'])
    assert lower<=upper<=end<=instant(expected['independent_observed_at'])
    assert start['python_executable']==expected['python_executable']
    assert terminal['process_terminal_observed'] is True
    assert type(terminal['exit_code']) is int and terminal['exit_code']==0
    assert terminal['supervisor_observation_failure'] is None
    assert terminal['driver_source_SHA_rechecked'] is True
    assert terminal['child_output_directory']==expected['child_output_directory']
    assert terminal['Docker_container_terminal_state_observed'] is False
    assert terminal['child_start_exact_instant_not_claimed'] is True
    assert terminal['new_CPU_RAM_thread_affinity_or_GPU_limits_added'] is False
    assert terminal['scientific_acceptance'] is False
    seconds=terminal['supervisor_wall_seconds']
    assert type(seconds) in (int,float) and math.isfinite(seconds) and seconds>=0
    return dict(kind='teacher_single_pass_supervised_process_fields_v1',
        sequence_id=expected['sequence_id'],pid=start['pid'],
        spawn_requested_at=start['spawn_requested_at'],child_observed_at=start['child_observed_at'],
        supervisor_finished_observing_at=terminal['supervisor_finished_observing_at'],
        supervisor_wall_seconds=seconds,exit_code=0,
        child_start_exact_instant_not_claimed=True,Docker_terminal_state_validated=False,
        registered_record_SHA_and_actual_Task_source_binding_still_required=True,
        numerical_oracles_executed=False,scientific_acceptance=False)
