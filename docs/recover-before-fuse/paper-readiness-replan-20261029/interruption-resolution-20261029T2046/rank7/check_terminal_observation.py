"""Synthetic exceptions only; execute no HTTP, SSH, archive or real data."""
from pathlib import Path
import hashlib
import io
import json
import os
import tempfile
import types

P=Path(__file__).resolve().parent


class BadDiagnostic:
    def __init__(self,error):self.error=error
    def write(self,value):raise self.error('diagnostic stream unavailable')
    def flush(self):raise self.error('diagnostic stream unavailable')


class FakeEncoder:
    def __init__(self,stream):
        self.stream=stream;self.encoded=91;self.decoded=182;self.finished=False
    def proof(self):
        assert self.finished
        return dict(encoded_bytes=self.encoded,decoded_wire_bytes=self.decoded)


def main():
    candidate=(P/'prepared_remote_terminal_candidate.py').read_text()
    helper=(P/'terminal_observation.py').read_text()
    suffix=candidate[candidate.index("observation=TerminalObservation("):]
    cases=[]
    for name, primary, diagnostic in [
        ('connection_reset_with_good_stderr',ConnectionResetError,None),
        ('connection_reset_plus_broken_stderr',ConnectionResetError,BrokenPipeError),
        ('stdout_broken_pipe_plus_reset_stderr',BrokenPipeError,ConnectionResetError),
        ('integrity_assertion_plus_broken_stderr',AssertionError,BrokenPipeError),
        ('success_but_diagnostic_disconnected',None,BrokenPipeError)]:
        stderr=io.StringIO() if diagnostic is None else BadDiagnostic(diagnostic)
        def operation(url,headers,inventory,sequences,encoder,progress):
            progress(dict(phase='original_archive_stream',compressed_bytes=1234,verified_file_members=2))
            if primary is not None:
                raise primary('synthetic source failure containing Bearer synthetic-token')
            encoder.finished=True
            return dict(complete_archive_sha256='synthetic-only')
        engine=types.SimpleNamespace(read_original_http_archive_batch_to_wire=operation)
        fake_sys=types.SimpleNamespace(stderr=stderr,stdout=types.SimpleNamespace(buffer=io.BytesIO()),
                  modules={'single_xz_original_wire_stream':types.SimpleNamespace(SingleXZWriter=FakeEncoder)})
        with tempfile.TemporaryDirectory(prefix='synthetic-terminal-',dir=P) as folder:
            ns=dict(sys=fake_sys,root=Path(folder),engine=engine,os=os,hashlib=hashlib,
                    p=dict(url='unused-no-network',headers_in_memory={'Authorization':'Bearer synthetic-token'},inventory={},sources={}),
                    c=dict(sequences=['synthetic']))
            try:
                exec(compile(helper+'\n'+suffix,'synthetic_candidate_wrapper','exec'),ns)
            except SystemExit as e:
                expected=1 if primary else 0;assert e.code==expected
            else:
                raise AssertionError('wrapper did not retain exit status')
            target=Path(folder)/'source-terminal.json';raw=target.read_text();record=json.loads(raw)
            assert 'synthetic-token' not in raw
            assert record['exit_code']==expected and record['full_archive_SHA_passed']==(primary is None)
            assert record['archive_bytes_latest_observed']['bytes']==1234 and record['verified_file_members_latest_observed']==2
            assert record['output_encoded_bytes_fully_committed_to_writer']==91
            assert record['output_decoded_bytes_fully_returned_from_write']==182
            assert record['counters_may_exclude_incomplete_write_or_unreported_final_read']
            if primary:
                assert record['primary_failure']['error_type']==primary.__name__
                assert '[REDACTED]' in record['primary_failure']['message'] and record['primary_failure']['traceback']
            else:
                assert record['primary_failure'] is None
            if diagnostic:
                assert record['stderr_failure']['error_type']==diagnostic.__name__ and record['stderr_failure_count']>=1
            else:
                assert record['stderr_failure'] is None
            cases.append(dict(name=name,exit_code=record['exit_code'],primary_failure=record['primary_failure'],
                              stderr_failure=record['stderr_failure'],observed_counters_preserved=True,
                              secret_values_redacted=True,source_terminal_written=True))
    ns={};exec(compile(helper,'helper','exec'),ns)
    observation=ns['TerminalObservation'](io.StringIO())
    observation.capture_primary(ConnectionResetError('first'))
    observation.capture_primary(BrokenPipeError('secondary'))
    assert observation.primary_failure['error_type']=='ConnectionResetError'
    report=dict(kind='rank7_terminal_observability_synthetic_controls_v1',passed=True,
                cases=cases,first_failure_cannot_be_overwritten=True,
                candidate_REMOTE_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
                check_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                SSH_HTTP_or_archive_executed=False,real_source_retry=False,
                original_rank7_root_cause_known=False,original_transmission_problem_fixed=False)
    with (P/'synthetic-observability-controls.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(passed=True,cases=len(cases),first_failure_retained=True,
                         candidate_REMOTE_sha256=report['candidate_REMOTE_sha256'],remote_executed=False)))


if __name__=='__main__':main()
