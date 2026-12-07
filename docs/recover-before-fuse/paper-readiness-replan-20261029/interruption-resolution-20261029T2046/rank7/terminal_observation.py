"""Diagnostic wrapper only: never alter transport, compression, or SHA functions."""
import json
import time
import traceback


class TerminalObservation:
    def __init__(self, stderr, secret_values=()):
        self.stderr = stderr
        self.secret_values = tuple(str(v) for v in secret_values if v)
        self.started = time.monotonic()
        self.primary_failure = None
        self.stderr_failure = None
        self.stderr_failure_count = 0
        self.latest_progress = None
        self.latest_archive_bytes = None
        self.latest_verified_members = None

    def _redact(self, text):
        for value in self.secret_values:
            text = text.replace(value, '[REDACTED]')
            if value.startswith('Bearer '):
                text = text.replace(value[7:], '[REDACTED]')
        return text

    def exception_record(self, error):
        return dict(error_type=type(error).__name__, message=self._redact(str(error)),
                    traceback=self._redact(''.join(traceback.format_exception(type(error), error, error.__traceback__))))

    def capture_primary(self, error):
        if self.primary_failure is None:
            self.primary_failure = self.exception_record(error)

    def progress(self, value):
        record = dict(value, observed_at=time.time())
        self.latest_progress = record
        for key in ('compressed_bytes', 'compressed_bytes_read'):
            if key in record:
                self.latest_archive_bytes = dict(bytes=record[key], field=key,
                                                observed_at=record['observed_at'], final_complete_SHA=False)
        if 'verified_file_members' in record:
            self.latest_verified_members = record['verified_file_members']
        try:
            print(json.dumps(record), file=self.stderr, flush=True)
        except (BrokenPipeError, ConnectionResetError, OSError) as error:
            self.stderr_failure_count += 1
            if self.stderr_failure is None:
                self.stderr_failure = self.exception_record(error)

    def terminal(self, code, encoder=None, result=None):
        encoded = decoded = finished = None
        if encoder is not None:
            encoded, decoded, finished = encoder.encoded, encoder.decoded, encoder.finished
        return dict(at=time.time(), exit_code=code, wrapper_wall_seconds=time.monotonic()-self.started,
                    primary_failure=self.primary_failure, stderr_failure=self.stderr_failure,
                    stderr_failure_count=self.stderr_failure_count,
                    archive_bytes_latest_observed=self.latest_archive_bytes,
                    verified_file_members_latest_observed=self.latest_verified_members,
                    output_encoded_bytes_fully_committed_to_writer=encoded,
                    output_decoded_bytes_fully_returned_from_write=decoded,
                    output_encoder_finished=finished,
                    counters_may_exclude_incomplete_write_or_unreported_final_read=True,
                    latest_progress=self.latest_progress,
                    full_archive_SHA_passed=bool(code == 0 and result is not None),
                    credentials_persisted=False, sender_payload_files_created=False,
                    numeric_execution=False, automatic_retry=False)
