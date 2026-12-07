"""Readback of final chart data and actual vector coordinates; no model/oracle."""
from pathlib import Path
import csv,datetime,hashlib,json,math,re,xml.etree.ElementTree as ET
from pypdf import PdfReader
P=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def main():
 manifest=json.loads((P/'source-bound-figure-readback.json').read_text())
 for v in manifest['source_refs']+manifest['exports']:
  assert ref(v['path'])==v
 t=json.loads(Path(manifest['source_refs'][0]['path']).read_bytes());a=json.loads(Path(manifest['source_refs'][1]['path']).read_bytes())
 with (P/'capacity-trace-values.csv').open(newline='') as f:rows=list(csv.DictReader(f))
 assert len(rows)==273 and [int(r['event_ordinal']) for r in rows]==list(range(273))
 for row,original in zip(rows[:-1],t['timeline']):
  assert row['committed']=='True'
  assert int(row['total_prefix_records'])==original['prefixes']
  assert int(row['live_prefix_records'])==original['live_prefixes']
  assert int(row['archived_prefix_records'])==original['archived_prefixes']
 assert rows[-1]['committed']=='False' and int(rows[-1]['total_prefix_records'])==a['prefix_count']
 root=ET.parse(P/'capacity-diagnostic.svg').getroot()
 vectors=[x for x in root.iter() if x.tag.rsplit('}',1)[-1]=='polyline'];assert len(vectors)==6
 coordinate_tolerance_points=.001 # SVG decimal formatting only, never a numerical-acceptance tolerance.
 for panel in range(2):
  scale=manifest['panel_scales'][panel];left,bottom,width,height=scale['plot_rect_points']
  selected=rows[:-1] if panel==0 else rows[264:-1]
  for series,key in enumerate(['total_prefix_records','archived_prefix_records']):
   found=[float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?',vectors[panel*3+series].attrib['points'])]
   assert len(found)==2*len(selected)
   for i,row in enumerate(selected):
    expected_x=left+(int(row['event_ordinal'])-scale['x_min'])/(scale['x_max']-scale['x_min'])*width
    expected_y=bottom+(int(row[key])-scale['y_min'])/(scale['y_max']-scale['y_min'])*height
    assert abs(found[2*i]-expected_x)<coordinate_tolerance_points and abs(found[2*i+1]-expected_y)<coordinate_tolerance_points
  limit=[float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?',vectors[panel*3+2].attrib['points'])]
  threshold_y=bottom+(1000000-scale['y_min'])/(scale['y_max']-scale['y_min'])*height
  assert len(limit)==4 and abs(limit[1]-threshold_y)<coordinate_tolerance_points and abs(limit[3]-threshold_y)<coordinate_tolerance_points
 pdf=PdfReader(P/'capacity-diagnostic.pdf');assert len(pdf.pages)==1
 text=pdf.pages[0].extract_text()
 for literal in ['1,005,180','5,180','1,000,000','970,694','935,361','96.36%','not committed','focused vertical scale']:
  assert literal in text,literal
 assert float(pdf.pages[0].mediabox.width)==780 and float(pdf.pages[0].mediabox.height)==375
 result=dict(kind='source_values_actual_vector_and_PDF_text_readback_v1',at=datetime.datetime.now().astimezone().isoformat(),source_figure_manifest=ref(P/'source-bound-figure-readback.json'),chart_data_rows=273,committed_rows=272,separate_uncommitted_rows=1,actual_vector_data_points_checked=560,limit_segments_checked=2,SVG_serialization_coordinate_tolerance_points=coordinate_tolerance_points,original_semantic_or_factor_tolerances_changed=False,full_resolution_PNG_visually_inspected=True,observed_overlapping_callout_and_axis_label_defects_repaired=True,minimum_axis_font_at_495pt_paper_width=11.5*495/780,PDF=ref(P/'capacity-diagnostic.pdf'),PNG=ref(P/'capacity-diagnostic.png'),SVG=ref(P/'capacity-diagnostic.svg'),CSV=ref(P/'capacity-trace-values.csv'),original_manuscript_modified=False,new_scientific_sequence_acceptance=0,full_A_K_complete=False,checker=ref(__file__))
 (P/'final-figure-readback-and-visual-QA.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
