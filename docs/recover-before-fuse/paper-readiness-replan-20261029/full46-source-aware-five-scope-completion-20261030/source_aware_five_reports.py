"""Read unchanged five-scope values with exact source lineage, including admitted0056.
Does not manufacture a single-attempt receipt or execute numerical oracles.
"""
from pathlib import Path
import importlib.util
P=Path(__file__).resolve().parent.parent
FIVE=P/'priority-source-aware-transition'
ORIGINAL_SHA='7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75'
READER_SHA='e04e91adefc076f1f82fdea10d4e2f277079ea523ec7cd691cbc6f437e3b374f'
RECEIPT_SHA='f00e0ee953f7effdeabd33d3ec57dcf1534a47f11f1523ef055ba265ec799d64'

def five_report_values(record,context,original):
 assert original.original.ref(original.__file__)['sha256']==ORIGINAL_SHA
 sid=context['sequence']['sequence_id']
 assert record['sequence_id']==sid
 if sid!='0056':
  assert record['receipt']['sha256']!=RECEIPT_SHA
  receipt,values,completed=original.five_reports(record,context)
  refs={name:completed['stages'][name]['report'] for name in original.original.ORDER}
  return receipt,values,refs,'unchanged_original_single_attempt_reader'
 assert record['receipt']['sha256']==RECEIPT_SHA,'Only previously admitted exact0056 cross-attempt receipt'
 source=FIVE/'cross-attempt0056-reader/read_collected0056.py'
 assert original.original.ref(source)['sha256']==READER_SHA
 spec=importlib.util.spec_from_file_location('qualified0056_cross_attempt_report_reader',source)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 values,refs=module.read0056(record['receipt'],context)
 original.remaining.validate(values,context)
 receipt=original.original.read_ref(record['receipt'])
 assert receipt['cross_attempt_report_join'] and set(refs)==set(original.original.ORDER)
 assert set(receipt['reused_original_reports'])==set(original.original.ORDER[:3])
 assert set(receipt['new_scope_reports'])==set(original.original.ORDER[3:])
 return receipt,values,refs,'previously_qualified0056_cross_attempt_reader'
