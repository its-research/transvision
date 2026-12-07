"""Evaluator-only native signed-extent candidate; no inference parser changes."""
from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path
import sys
ROOT=Path('/Users/lbin/transvision')
sys.path.insert(0,str(ROOT))
from tools.event_track_v2x import prepare_v2v4real_ground_truth as producer
from transvision.models.event_track_v2x import v2v4real_ground_truth as geometry
from transvision.models.event_track_v2x.paper_evaluation_policy import VEHICLE_PROTOCOL
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('signed_native_GT_candidate',HERE/'native_signed_annotations.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
# Scope is the evaluator process. Default production parsers remain unchanged.
producer.SOURCES=(*producer.SOURCES,str(Path(__file__).resolve().relative_to(ROOT)),str((HERE/'native_signed_annotations.py').relative_to(ROOT)))
producer.VEHICLE_GT_RECIPE='v2v4real-real-matrix-late-gt-native-vehicle-signed-extents-first-id-two-stage-roi-v2'
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 for key in ('volume','receipt-sha256','ego-agents','oracle-root','output'):parser.add_argument('--'+key,required=True)
 args=parser.parse_args()
 original=geometry.read_annotations
 try:
  geometry.read_annotations=helper.read_native_signed_annotations
  producer.prepare(Path(args.volume),args.receipt_sha256,Path(args.ego_agents),Path(args.output),oracle_root=Path(args.oracle_root),evaluation_protocol=VEHICLE_PROTOCOL)
 finally:geometry.read_annotations=original
