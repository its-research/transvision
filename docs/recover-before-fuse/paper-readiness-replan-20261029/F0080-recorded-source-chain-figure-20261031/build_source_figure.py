"""Vector source-provenance figure, not a new numerical experiment."""
from pathlib import Path
import datetime,hashlib,json
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor,white
from reportlab.pdfbase.pdfmetrics import stringWidth
P=Path(__file__).resolve().parent
S=P.parent/'F0080-same-preallocation-state-input-inventory-20261031'
def ref(f):
 b=f.read_bytes();return dict(path=str(f.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read_pin(pin):
 assert ref(Path(pin['path']))==pin;return json.loads(Path(pin['path']).read_bytes())
def main():
 q=json.loads((S/'held-same-preallocation-intervention-protocol.json').read_bytes());chain=read_pin(q['recorded_existing_probe_generation_chain']);integer=read_pin(q['independent_existing_source_readback']);lineage=read_pin(q['qualified_source_lineage']);baseline=json.loads((S/'baseline-complete-readback.json').read_bytes())
 assert baseline['all66_selections396_candidate_labels18_features_and256_charged_steps_verified'] and baseline['all7_final_action_roots_original_oracle_verified']
 for key in ['actual_start','actual_exit','baseline_result']:read_pin(baseline[key])
 rows=chain['recorded_selected_probe_chain'];assert len(rows)==4 and [r['trace_index'] for r in rows]==[0,1,2,3]
 assert [r['recorded_charged_steps'] for r in rows]==[13,13,13,155]
 for row in rows:
  before=read_pin(row['before']);after=read_pin(row['after']);assert before['prefix_count']==row['prefixes_before'] and after['prefix_count']==row['prefixes_after']
 assert integer['integer_chain_added_nodes']==155 and integer['prior175_history_nodes_reconstructed_after_depth33']==142 and integer['new188_suffix_nodes']==13
 assert lineage['prior_covering_residual_region']['depth']==33 and lineage['prior_covering_residual_region']['handle']==457
 assert lineage['recovered_projection_not_any_previous_active_class'] and lineage['recovered_projection_in_unique_previous_residual_region_after_exclusions'] and lineage['recovered_projection_not_previously_discovered']
 assert lineage['selected']['output_handle']==667 and not lineage['selected']['merge_projection'] and not lineage['selected']['expired_output_only']
 full_audit=read_pin(q['raw_committed_payloads']['10/audit'])
 assert len(full_audit['allocation_trace'])==66 and all(v['component']==41 for v in full_audit['allocation_trace'])
 assert sum(v['charged_search_steps'] for v in full_audit['allocation_trace'][:4])==194
 assert sum(v['charged_search_steps'] for v in full_audit['allocation_trace'][4:])==62
 assert all(v['work_kind']=='recoverable_prefix_refinement' for v in full_audit['allocation_trace'][4:])
 bounds=q['recorded_model_target_and_bounds'];assert bounds['before']==bounds['after']==1. and bounds['target']==0. and not bounds['numeric_certificate']
 data=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_recorded_chain_source_figure_data_v1',sources=dict(protocol=ref(S/'held-same-preallocation-intervention-protocol.json'),chain=q['recorded_existing_probe_generation_chain'],integer=q['independent_existing_source_readback'],lineage=q['qualified_source_lineage'],complete66_baseline=ref(S/'baseline-complete-readback.json'),full66_raw_audit=q['raw_committed_payloads']['10/audit']),scope=dict(dataset='SPD train',seed=1337,sequence='0080',event=10,component=41),prior_active_handles=[362,202,175],covered_prefix_depth=33,prior_history_nodes=175,current_history_nodes=188,reconstructed_old_history=142,new_incoming_nodes=13,selected_steps=[dict(trace_index=r['trace_index'],base=r['recorded_operation']['base'],kind=r['recorded_kind'],steps=r['recorded_charged_steps'],prefix_rows_before=r['prefixes_before'],prefix_rows_after=r['prefixes_after']) for r in rows],first_four_proposal_charged_steps=194,later_same_component_refinement_charged_steps=62,total_component41_and_global_search_steps=256,selected_probe_model_bounds=bounds,source_only_no_new_numeric_or_counterfactual=True,physical_GT_benefit_not_proven=True,full_F_H_I_K_A_K_complete=False)
 with (P/'figure-source-data.json').open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2);f.write('\n')
 out=P/'output/pdf';out.mkdir(parents=True,exist_ok=True);path=out/'0080-recorded-recovery-source-and-cost.pdf';assert not path.exists()
 W,H=520,470;c=canvas.Canvas(str(path),pagesize=(W,H),pageCompression=1,invariant=1)
 c.setTitle('Recorded recovered class: source lineage and search cost');c.setAuthor('Recover Before Fuse evidence audit');c.setSubject('Recorded provenance only; no isolated causal or GT quality claim')
 ink=HexColor('#18313c');muted=HexColor('#4c626a');old=HexColor('#006e74');incoming=HexColor('#bf7e18');prior=HexColor('#d9e4e6');edge=HexColor('#b2c2c7');checks=[]
 def text(x,y,value,size=8.5,bold=False,color=ink,align='left'):
  font='Helvetica-Bold' if bold else 'Helvetica';width=stringWidth(value,font,size);left=x-width/2 if align=='center' else x-width if align=='right' else x
  assert 10<=left and left+width<=W-10 and 8<=y<=H-8,(value,left,width,y)
  checks.append(dict(text=value,x=left,y=y,width=width,font=font,font_size=size));c.setFillColor(color);c.setFont(font,size)
  (c.drawCentredString if align=='center' else c.drawRightString if align=='right' else c.drawString)(x,y,value)
 def rect(x,y,w,h,color):c.setFillColor(color);c.rect(x,y,w,h,stroke=0,fill=1)
 text(18,448,'Recorded recovery: source lineage and search cost',14,True)
 text(18,432,'SPD train / seed 1337 / sequence 0080 / event 10 / component 41',8.8,color=muted)
 text(18,408,'A  An old residual class becomes an explicit current output',10.5,True)
 text(18,391,'Event 9: 3 explicit classes; the selected old class was covered only by region 457.',8.7)
 text(18,377,'Event 10 has no merge or expiry-only output; the old class was not previously discovered.',8.4)
 x0=54;scale=412/188
 rect(x0,340,33*scale,16,prior);rect(x0+33*scale,340,142*scale,16,old);rect(x0+175*scale,340,13*scale,16,incoming)
 text(x0+16.5*scale,345,'33 stored',8.1,align='center')
 text(x0+104*scale,345,'142 old nodes reconstructed',8.5,True,white,align='center')
 text(x0+181.5*scale,345,'13 new',8.1,True,white,align='center')
 for depth in [0,33,175,188]:
  x=x0+depth*scale;c.setStrokeColor(muted);c.setLineWidth(.5);c.line(x,337,x,333);text(x,321,str(depth),8.4,align='center')
 text(54,362,'covered prefix',8.3,color=muted);text(466,362,'output root 667',8.3,True,align='right')
 text(260,304,'Depth along the chosen identity history',8.5,color=muted,align='center')
 text(18,280,'B  First four recorded operations of the complete 66-step trace',10.2,True)
 text(405,263,'Stored prefix rows',8.3,color=muted)
 barx=158;barscale=215/155
 for i,row in enumerate(data['selected_steps']):
  y=239-i*26;label=('History base ' if i<3 else 'Frontier base ')+str(row['base'])
  text(18,y+3,str(i)+': '+label,8.8)
  if i<3:rect(barx,y,13*barscale,13,incoming)
  else:rect(barx,y,142*barscale,13,old);rect(barx+142*barscale,y,13*barscale,13,incoming)
  text(barx+row['steps']*barscale+5,y+3,str(row['steps']),8.5,True)
  text(405,y+3,str(row['prefix_rows_before'])+' to '+str(row['prefix_rows_after']),8.5)
 for n in [0,50,100,150]:
  x=barx+n*barscale;c.setStrokeColor(edge);c.setLineWidth(.4);c.line(x,155,x,151);text(x,140,str(n),8.1,align='center')
 text(267,126,'Charged search steps',8.5,color=muted,align='center')
 text(18,109,'Component 41: first 4 proposals 194 + later 62 refinements = all 256 steps.',8.8,True)
 rect(18,76,484,24,HexColor('#edf3f3'))
 text(25,84,"Selected probe's model bound: 1.0 -> 1.0; teacher target: 0.0.",9.2,True)
 text(18,63,'Final conditional model risk: 0.001552; reported risk bound: 1.0; no numeric certificate.',8.5)
 text(18,43,'Recorded-source figure only. Search-off effects, GT quality and full 9D outputs are not evaluated.',8.1,color=muted)
 text(18,28,'Complete 66-step / 7-component baseline passed; no isolated causal comparison is shown.',8.2,color=muted)
 c.showPage();c.save()
 with (P/'vector-text-bounds.json').open('x') as f:json.dump(dict(page_points=[W,H],text_boxes=checks,all_text_within_page=True,smallest_font_size=min(r['font_size'] for r in checks)),f,indent=2);f.write('\n')
 print(json.dumps(dict(pdf=ref(path),data=ref(P/'figure-source-data.json'),new_numeric_or_counterfactual=False)))
if __name__=='__main__':main()
