"""Reconcile the full existing research contract; does not execute experiments."""
from pathlib import Path
import argparse,datetime,hashlib,json
P=Path(__file__).resolve().parent
ROOT=P.parent.parent.parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
def ref(p):
 p=Path(p).resolve();data=p.read_bytes();return {'path':str(p),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}

def teacher1337_qualified_counts(operating):
 """Current coverage comes from the pinned joined index, never prose literals."""
 pin=operating['evidence_refs']['teacher1337_current_qualified_source_model_index']
 assert ref(pin['path'])==pin
 index=json.loads(Path(pin['path']).read_bytes())
 assert index['source_task']=='da292c8e4a084b689f8b1daedbc42cbd'
 rows=index['rows'];assert len(rows)==46 and len({r['sequence'] for r in rows})==46
 joined=[r for r in rows if r['scoped_target_report_joined'] and r['factor_parity_accepted']]
 counts=dict(sequences=len(joined),total=46,remaining=46-len(joined),
  events=sum(r['events'] for r in joined),labels=sum(r['teacher_model_improvement_labels'] for r in joined),
  factors=sum(r['original_final_model_forward_rows'] for r in joined))
 assert counts['sequences']==index['full_scoped_qualified_sequences']
 assert counts['events']==index['full_scoped_qualified_events']
 assert counts['labels']==index['full_scoped_qualified_labels']
 assert counts['factors']==index['factor_qualified_rows']
 assert sorted(r['sequence'] for r in joined)==index['full_scoped_qualified_sequence_ids']
 snapshot=operating['current_snapshot']['teacher1337']
 assert snapshot['full_sequences']==counts['sequences'] and snapshot['remaining']==counts['remaining']
 return counts


def v2v_scoped_coverage(operating):
 """Separate accepted bound units from whole cohorts, metrics and G/H/I."""
 pin=operating['evidence_refs'].get('V2V_scoped_units_full_method_boundary')
 if pin is None:return None
 assert ref(pin['path'])==pin
 audit=json.loads(Path(pin['path']).read_bytes())
 assert audit['kind']=='G_H_I_evidence_grain_and_full_method_boundary_v1'
 for key in ('unit_plan','native_input_binding','qualified_six_scope_index','formal_contract'):
  assert ref(audit[key]['path'])==audit[key]
 for item in audit['all30_scope_reports_currently_rehashed']:
  assert ref(item['path'])=={k:item[k] for k in ('path','bytes','sha256')}
 units=json.loads(Path(audit['unit_plan']['path']).read_bytes())['units']
 bindings=json.loads(Path(audit['native_input_binding']['path']).read_bytes())
 keys={(u['seed'],u['delay_us'],u['sequence_id']) for u in units}
 accepted={(c['seed'],c['delay_us'],c['sequence_id']) for c in audit['qualified_scope_rows']}
 assert len(keys)==len(units)==audit['planned_units']==81
 assert accepted=={(c['seed'],c['delay_us'],c['sequence_id']) for c in bindings['exact_six_check_case_join']['cases']}
 assert len(accepted)==len(audit['qualified_scope_rows'])==audit['scoped_numeric_qualified_units']
 assert len(audit['all30_scope_reports_currently_rehashed'])==6*len(accepted)
 assert all(c['actual_allocation']=='bound' and not c['learned_priority_method_accepted'] and not c['native_metric_accepted'] for c in audit['qualified_scope_rows'])
 cohorts=audit['seed_delay_cohorts'];assert len(cohorts)==9
 complete=sum(sum(s==c['seed'] and d==c['delay_us'] for s,d,q in accepted)==9 for c in cohorts)
 assert complete==audit['verified_complete9sequence_cohorts']
 assert not audit['formal_G_accepted'] and not audit['formal_H_accepted'] and not audit['formal_I_accepted'] and not audit['publication_ready']
 return dict(accepted_units=len(accepted),planned_units=81,complete_cohorts=complete,total_cohorts=9,allocation='bound',formal_native_metrics=False,full_method=False,source_audit=pin)

def refresh_operating_coverage_markdown(operating):
 """Render current status from bound state; keep old prose in its saved snapshot."""
 path=P/'operating-plan-current.md';text=path.read_text()
 # An old launch narrative must not survive beside current qualified counts.
 # Neither render time nor this document edit is a new experiment observation.
 def replace_section(value, begin, end, replacement):
  assert value.count(begin)==value.count(end)==1
  left,rest=value.split(begin,1);_,right=rest.split(end,1)
  return left+replacement+'\n\n'+end+right
 snapshot=operating['current_snapshot'];queue={r['id']:r for r in operating['operating_queue']}
 backup=operating['evidence_refs']['current_plan_display_historical_backup']
 assert ref(backup['path'])==backup
 text=replace_section(text,'# Recover Before Fuse 当前执行与论文目标','## 三层可验收目标',
  '# Recover Before Fuse 当前执行与论文目标\n\n计划记录：'+operating['at']+
  '。各任务进展保留证据的实际采样时间；文档更新时间不代表计算推进。半小时定时任务已删除，活跃Goal按既有授权推进。\n\n'+
  '旧启动说明及旧控制结果完整保存在[历史计划快照]('+backup['path']+')；以下只显示当前状态，不将已完成0056或rank7读回继续列为活任务。')
 order=('teacher3407_optimized_replacement','teacher1337_remaining36',
  'teacher1337_rank1_six_lossless_storage_preparation','mainforest2027',
  'priority_linux','V2V_unit5','SparseCoop_native_integration')
 lines=['## 当前优先顺序','']
 for i,key in enumerate(order,1):
  row=queue[key];lines.append(str(i)+'. **'+key+'**：'+row['next'])
 text=replace_section(text,'## 当前优先顺序','## 观察到的科学覆盖','\n\n'.join(lines))
 marker='当前来源与运行证据：' if '当前来源与运行证据：' in text else '本轮实现与观察证据：'
 if marker in text:
  index=operating['evidence_refs']['teacher1337_current_qualified_source_model_index']
  lines=['当前来源与运行证据：','',
   '- [teacher1337完整来源与模型汇合索引]('+index['path']+')',
   '- [teacher3407最新实际阶段计数]('+snapshot['teacher3407']['current_progress_evidence']['path']+')',
   '- [完整A–K工作包、授权与完成门槛]('+str(P/'publication-readiness-plan.md')+')']
  if 'latest_user_progress_runtime_summary' in operating['evidence_refs']:
   pin=operating['evidence_refs']['latest_user_progress_runtime_summary'];assert ref(pin['path'])==pin
   lines.append('- [分阶段墙钟、CPU增量及平台只读观察]('+pin['path']+')')
  text=replace_section(text,marker,'## 用户最新GPU策略','\n'.join(lines))
 # The previous hard-coded eleven-sequence link became stale after later joins.
 lines=text.splitlines();index=operating['evidence_refs']['teacher1337_current_qualified_source_model_index']
 lines=[('当前1337完整覆盖以[当前SHA绑定来源与模型汇合索引]('+index['path']+')为准；所有旧索引保留为历史。' if line.startswith(('当前1337覆盖来自','当前1337完整覆盖以')) else line) for line in lines]
 text='\n'.join(lines)+'\n'
 begin='## 观察到的科学覆盖';end='## 减少管理开销'
 assert text.count(begin)==text.count(end)==1
 before,rest=text.split(begin,1);_,after=rest.split(end,1)
 c=teacher1337_qualified_counts(operating)
 snapshot=operating['current_snapshot'];t=snapshot['teacher3407'];source=snapshot['source_batches']
 v2v=v2v_scoped_coverage(operating)
 v2v_row=('| V2V | '+str(v2v['accepted_units'])+'/'+str(v2v['planned_units'])+' bound回放分项；完整9序列cohort '+str(v2v['complete_cohorts'])+'/'+str(v2v['total_cohorts'])+' | 原生指标、全部方法主表及I0/I1仍须独立完成 |') if v2v else '| V2V | 5/81单元 | 容量事务、姿态原生协议及其余完整单元 |'
 attempt=snapshot['teacher1337'].get('current_active_sequence_attempt',{})
 phase=(str(attempt['sequence'])+'首次完整验收已启动，仍须原终态、六项/因子及完整来源收集') if attempt.get('status')=='running_first_authorized_full_attempt' else '按已授权串行前驱及实际准入推进'
 body=['','',
  '计数依据为机器可读运营计划中的SHA绑定证据；各运行观察保留原采样时间，文件更新时间不代表实验进度。','',
  '| 路径 | 完整或分项覆盖 | 下一缺口 |','|---|---|---|',
  '| teacher1337 | {sequences}/{total}完整；{events}事件、{labels}标签、{factors}因子行 | 余{remaining}序列；'.format(**c)+phase+' |',
  '| teacher3407 | 五项'+str(t['five_scope_sequences'])+'/'+str(t['total_sequences'])+'、'+str(t['five_scope_events'])+'事件；完整六项'+str(t['complete_six_scope_sequences'])+'/'+str(t['total_sequences'])+' | 原五项余'+str(t['total_sequences']-t['five_scope_sequences'])+'序列；目标/轨迹、原因子及同库同源汇合 |',
  '| 主森林2027 | 6/46完整 | 40序列；A100物理不重叠且准入通过后已授权一次 |',
  v2v_row,
  '| 原始来源 | '+str(source['complete_SHA_groups'])+'/'+str(source['total_groups'])+'组完整SHA | 来源资格不替代数值验收；继续逐序列存储和独立验收 |','',
  '五项覆盖不等于完整teacher，来源组完成不等于数值验收。总ETA未知。','','']
 path.write_text(before+begin+'\n'.join(body)+end+after)

def apply_operating_overlay(plan, rows, phases, queue):
 """Apply durable orchestration policy after all legacy evidence reconciliation.

 Does not execute experiments. Observations retain their real timestamps; neither
 process absence nor an approved launch is promoted to numerical qualification.
 """
 path=P/'operating-plan-current.json'
 if not path.exists():
  return None
 operating=json.loads(path.read_bytes())
 # Reject stale dispatch references before rendering or publishing a current plan.
 # Historical source records remain preserved in their original snapshots.
 from validate_current_dispatch_view import validate as validate_dispatch_view
 validate_dispatch_view(operating)
 qualified1337=teacher1337_qualified_counts(operating)
 v2v=v2v_scoped_coverage(operating)
 if v2v:
  plan['V2V_source_bound_unit_scope']=v2v
  row=next(item for item in rows if item['package']=='G')
  row['verified_scope']='V2V '+str(v2v['accepted_units'])+'/'+str(v2v['planned_units'])+'是bound分配回放的独立数值分项；3种子×3延迟×9序列，已核实完整cohort '+str(v2v['complete_cohorts'])+'/9。首1337/delay0仅783帧/217879预测；原生指标、完整learned方法及全部G方法主表未合格。SPD val仍为已见探索性。'
  row['scoped_unit_audit']=v2v['source_audit']
 lagged_pin=operating['evidence_refs'].get('F_fixed0002_lagged_output_source_observation')
 if lagged_pin:
  assert ref(lagged_pin['path'])==lagged_pin
  lagged=json.loads(Path(lagged_pin['path']).read_bytes())
  for key in ('source_byte_readback','analysis','independent_readback','prior_event3_negative_evidence'):
   assert ref(lagged[key]['path'])==lagged[key]
  assert lagged['first_actual_output_difference_event']==4
  assert lagged['event4_prediction_counts']=={'main':34,'off':38}
  assert lagged['event4_changed_common_tracks']==2
  assert lagged['additional_component38_history_also_changes']
  assert not any(lagged[k] for k in ('same_prestate_single_event_causal_effect_proven','GT_quality_gain_proven','new_numeric_acceptance','full_F_accepted','full_A_K_complete'))
  row=next(item for item in rows if item['package']=='F')
  row['verified_scope']+=' 同一固定0002案例的后续只读追踪发现事件4实际输出34对38条、2条共同轨迹载荷不同；独立递归SQL根路径核对通过。事件3的39历史差异传入38/39合并，但38历史也同时改变，未证明单事件因果或GT质量收益；不推翻事件3当时28条输出相同的负例。'
  row['lagged_output_source_observation']=lagged_pin
  row['remaining_actions'].append('对固定事件4分离38/39历史约束的同完整prestate干预、原数值/成本和GT指标仍缺；保留原预算及独立授权门槛，不能以轨迹数量差代替质量收益。')
  plan['continuation_preparation']['F_fixed0002_lagged_output_source']=lagged_pin
 lagged_figure_pin=operating['evidence_refs'].get('F_fixed0002_delayed_output_vector_figure')
 if lagged_figure_pin:
  assert ref(lagged_figure_pin['path'])==lagged_figure_pin
  figure=json.loads(Path(lagged_figure_pin['path']).read_bytes())
  for key in ('source_data','actual_PDF_readback','PDF','color_preview','grayscale_paper_width_preview','caption','renderer','checker','source_reproducer'):
   assert ref(figure[key]['path'])==figure[key]
  assert figure['all16_actual_PDF_table_cells_match_source'] and figure['final_color_and_grayscale_pixels_visually_inspected']
  assert figure['no_counterfactual_replay_outputs_or_posterior_values_inferred']
  assert not figure['full_F_or_K_or_A_K_complete'] and figure['new_qualified_sequences']==0
  plan['continuation_preparation']['F_fixed0002_delayed_output_vector_figure']=lagged_figure_pin
  row=next(item for item in rows if item['package']=='K')
  row['verified_scope']+=' 固定0002后续观测矢量案例图已按原约束谓词、PDF16单元及彩色/灰度论文宽度渲染核验；图明确区分已观察输出、历史约束成员资格和未识别的因果/质量收益，不新增正式指标或完整F/K验收。'
 premise_pin=operating['evidence_refs'].get('F_original_four_premise_independent_arithmetic')
 if premise_pin:
  assert ref(premise_pin['path'])==premise_pin
  premise=json.loads(Path(premise_pin['path']).read_bytes())
  for key in ('original_full_goal_source','rational_report','independent_readback','producer','reader','actual_first_attempt_claim'):
   assert ref(premise[key]['path'])==premise[key]
  rr=json.loads(Path(premise['rational_report']['path']).read_bytes());ir=json.loads(Path(premise['independent_readback']['path']).read_bytes())
  for pin in rr['source_pins']:assert ref(pin['path'])==pin
  assert ir['report']==premise['rational_report'] and ir['accepted']['cases']==4 and ir['controls_passed']==11
  assert premise['source_literal_cases']==4 and premise['source_fixtures_reused_not_new_scenarios']
  assert premise['actual_producer_exit_code']==premise['actual_reader_exit_code']==0
  assert not any(premise[k] for k in ('production_runtime_premise_detection_validated','new_dataset_model_or_event_replay','original_semantic_and_factor_tolerances_changed','formal_same_resource_measurement','full_F_accepted','full_A_K_complete'))
  assert premise['all_four_invalid_unconditional_guarantees_refuted'] and premise['all_real_data_or_tracking_quality_claims_rejected']
  row=next(item for item in rows if item['package']=='F')
  row['verified_scope']+=' 四类原始前提反例已按源码字面值完成有理数及独立90位Decimal核对：未经证实kappa、删动作、模型失准及未记耦合因子均可使相应无条件保证失效。11项篡改检查通过；这是离线原夹具数学反例的独立证据，不新增场景、不证明生产程序自动检测前提或真实跟踪收益。'
  row['original_four_premise_exact_fixture_evidence']=premise_pin
  row['remaining_actions']=[a.replace('检查Z、遗漏质量、前沿界、η、κ、同动作集regret及非平凡界。','现有四类原夹具前提反例已独立核对；仍须完整部署/真实输入上的Z、遗漏质量、前沿界、η、有效κ、共同动作集及组件条件独立适用性和非平凡界，不能以这些离线反例替代。') for a in row['remaining_actions']]
  plan['continuation_preparation']['F_original_four_premise_exact_fixture']=premise_pin
 native_stats_pin=operating['evidence_refs'].get('K_stage1_full_native_bootstrap_current_byte_chain')
 if native_stats_pin:
  assert ref(native_stats_pin['path'])==native_stats_pin
  native_stats=json.loads(Path(native_stats_pin['path']).read_bytes())
  for key in ('original_receipt','original_plan','all13_draw_metric_values','original_source_scoped_reuse'):
   assert ref(native_stats[key]['path'])==native_stats[key]
  for pin in native_stats['all18_original_input_current_SHA']:assert ref(pin['path'])==pin
  assert len(native_stats['all18_original_input_current_SHA'])==18
  assert (native_stats['seed'],native_stats['replicates'],native_stats['sequences'],native_stats['native_metrics'],native_stats['raw_runs'])==(1337,10000,21,15,13)
  assert native_stats['npy_header']['shape']==[13,10000,15]
  assert native_stats['global_TP_GT_recall_thresholds_recomputed_in_original_run'] and native_stats['exact_original_author_score_subset_cache_bound']
  assert native_stats['all6_M4_M0_intervals_exactly_match_original_native_receipt'] and native_stats['M3_failed_seed_excluded_from_qualified_inference'] and native_stats['M1_deterministic_SD_remains_undefined']
  assert not native_stats['new_metric_engine_or_bootstrap_execution'] and not native_stats['new_dataset_or_model_acceptance'] and not native_stats['full_K_or_A_K_complete']
  row=next(item for item in rows if item['package']=='K')
  row['verified_scope']+=' 原独立nuScenes配对统计组件的13原run×10000共享序列draw×15指标数组及18输入已全SHA重验；每draw按原全局TP/GT重选40 recall阈值，非逐序列指标均值。M4−M0原六项区间精确复用，AMOTA区间[-0.0963958958,-0.0419952325]不含零；AMOTP、FP、IDS区间包含零。原SPD已见探索性、米制AMOTP及各run最大MOTA操作点边界保留；M3失败不进入合格推断，M1不虚构样本SD，未重跑bootstrap。'
  row['existing_native_stage1_statistics']=native_stats_pin
  plan['continuation_preparation']['K_existing_native_stage1_statistics']=native_stats_pin
 floor_pin=operating['evidence_refs'].get('V2V272_conditional_preallocation_capacity_floor')
 if floor_pin:
  assert ref(floor_pin['path'])==floor_pin
  floor=json.loads(Path(floor_pin['path']).read_bytes())
  for key in ('analysis','independent_readback','analyzer','checker','preserved_readonly_schema_correction'):
   assert ref(floor[key]['path'])==floor[key]
  analysis=json.loads(Path(floor['analysis']['path']).read_bytes());checked=json.loads(Path(floor['independent_readback']['path']).read_bytes())
  assert checked['report']==floor['analysis'] and checked['passed']==11
  for key in ('readback','contract','registered_archive'):assert ref(analysis[key]['path'])==analysis[key]
  for pin in analysis['actual_runtime_sources']:assert ref(pin['path'])==pin
  assert (floor['conditional_minimum_prefix_records'],floor['original_cap'],floor['necessary_difference'])==(1005180,1000000,5180)
  assert len(analysis['live_components'])==38 and all(v['prefix_rows']==v['member_rows']+1 for v in analysis['live_components'])
  assert analysis['archived_prefix_records']+analysis['live_member_rows']+analysis['live_root_records']==floor['conditional_minimum_prefix_records']
  assert floor['failure_guard_before_allocation'] and floor['current_event_lower_work_or_GPU_batch_not_a_fix_for_fixed_snapshot']
  assert floor['surplus_rows_not_declared_prunable_or_unnecessary'] and floor['not_universal_impossibility_proof_for_other_earlier_trajectories']
  assert not floor['new_lossless_representation_or_allocation_solution_validated'] and floor['new_failed_event_calls']==0 and not floor['original_source_or_process_or_resource_limits_modified'] and not floor['full_unit5_or_A_K_accepted']
  row=next(item for item in rows if item['package']=='G')
  row['verified_scope']+=' 已从原272冷缓存单事件诊断的259组件及实际冻结源码独立核对：38活表均为成员数+根的完整路径最小值，固定归档970394+活成员34748+根38，在搜索分配前就需1005180记录，超过原cap5180。仅降当前work或GPU batch不能修复这一固定快照；这是条件容量下限，不是所有先前轨迹或新算法均不可行的证明。'
  row['conditional_V2V272_preallocation_floor']=floor_pin
  row['remaining_actions'].append('V2V单元5须在保留全部支持/历史计费、原预算和容差的前提下研究更早避免记录物化或显式新无损表示；94578历史单链基线差不等于可删除记录，也尚无可行性证明。未授权自动重放失败事件或改cap。')
  plan['continuation_preparation']['V2V272_conditional_preallocation_floor']=floor_pin
 lineage_pin=operating['evidence_refs'].get('F_qualified0080_source_lineage_complete')
 if lineage_pin:
  assert ref(lineage_pin['path'])==lineage_pin
  lineage=json.loads(Path(lineage_pin['path']).read_bytes())
  for key in ('authorized_exit','authorization','entry','source_lineage','complete_database_full_SHA_rebind'):
   assert ref(lineage[key]['path'])==lineage[key]
  assert json.loads(Path(lineage['authorized_exit']['path']).read_bytes())['exit_code']==0
  assert lineage['all5_source_metadata_pins_current_full_SHA'] and lineage['integer_parent_depth_root_paths_reread']==5
  assert lineage['current188_projection_equals_previous175'] and lineage['previous_residual_coverage_and_exclusions_checked']
  assert lineage['current_returned_output667_is_recovered_class'] and lineage['complete_source_lineage_not_isolated_causal_or_GT_gain']
  assert lineage['new_numeric_qualified_sequences']==0 and lineage['earlier_failures_preserved'] and not lineage['full_F_K_A_K_accepted']
  row=next(item for item in rows if item['package']=='F')
  row['verified_scope']+=' 原合格0080的事件10/component41/output667恢复见证已按原完整数据库SHA、commit及5整数祖先路径读回：188当前根的前175投影属于事件9的残余前沿且不是此前活跃类；无合并、非过期输出、此前未发现。此为真实来源链，不是同prestate的recovery-off干预，不证明GT质量或独立因果收益，也不并入原42物理代理分母。'
  row['qualified0080_historical_source_lineage']=lineage_pin
  plan['continuation_preparation']['F_qualified0080_historical_source_lineage']=lineage_pin
 preallocation_pin=operating['evidence_refs'].get('F0080_original_preallocation_input_and_generation_chain')
 if preallocation_pin:
  assert ref(preallocation_pin['path'])==preallocation_pin
  protocol=json.loads(Path(preallocation_pin['path']).read_bytes())
  for key in ('qualified_source_lineage','all_live_source_snapshot_readback','recorded_existing_probe_generation_chain','independent_existing_source_readback','same_preallocation_input'):
   assert ref(protocol[key]['path'])==protocol[key]
  independent=json.loads(Path(protocol['independent_existing_source_readback']['path']).read_bytes())
  for pin in independent['actual_producer_sources'].values():assert ref(pin['path'])==pin
  initial=json.loads(Path(protocol['all_live_source_snapshot_readback']['path']).read_bytes())
  for row in initial['canonical_snapshots']:
   assert ref(row['canonical_snapshot']['path'])==row['canonical_snapshot']
  probes=json.loads(Path(protocol['recorded_existing_probe_generation_chain']['path']).read_bytes())
  for pin in probes['unique_existing_snapshot_payloads']:assert ref(pin['path'])==pin
  assert len(initial['canonical_snapshots'])==7 and initial['total_raw_canonical_bytes']==244326
  assert (independent['integer_chain_added_nodes'],independent['prior175_history_nodes_reconstructed_after_depth33'],independent['new188_suffix_nodes'])==(155,142,13)
  assert independent['selected_probe667_root_and_prefix_SHA_equal_actual_committed_output'] and independent['current_action_new_materialization_prefixes']==0
  assert not independent['causal_search_off_or_history_support_intervention_executed'] and not independent['physical_GT_gain_proven']
  assert protocol['recorded_model_target_and_bounds']['before']==protocol['recorded_model_target_and_bounds']['after']==1. and protocol['recorded_model_target_and_bounds']['target']==0.
  assert not protocol['current_completion']['independent_baseline_replay_or_control_executed'] and not protocol['current_completion']['full_F_H_I_K_A_K_complete']
  row=next(item for item in rows if item['package']=='F')
  row['verified_scope']+=' 原0080事件10已完整读回7初始搜索快照244326字节和4次所选旧probe的5份唯一快照：前三次只各补13新节点；第四次从深度33补155节点，包含142旧历史+13新增，首次出现667且与最终输出整数根/前缀SHA一致；原动作新增前缀0。其model bound1→1、target0仍是零改进标签；这是既有操作来源证据，不是新反事实、同资源收益或GT优势。当前工作树两关键模块不同，后续只能使用已找回的原实际冻结版本。'
  row['source_0080_preallocation_inputs_and_recorded_generation']=preallocation_pin
  row['remaining_actions'].append('对0080原7组件/66步进行独立基线复现后，分离搜索恢复与共同合法动作解码，核算晚期动作恢复；不得预先限制合法动作以制造收益。输入快照不是事件9完整在线检查点，实际控制、条件9D输出、GT及同资源完整证据仍未完成。')
  plan['continuation_preparation']['F_original0080_preallocation_provenance']=preallocation_pin
 baseline_pin=operating['evidence_refs'].get('F0080_full66_independent_baseline_entry_ready')
 if baseline_pin:
  assert ref(baseline_pin['path'])==baseline_pin
  ready=json.loads(Path(baseline_pin['path']).read_bytes())
  for key in ('entry','collector','source_preparation_controls','input_manifest','original_frozen_oracle_pins','preallocation_protocol'):
   assert ref(ready[key]['path'])==ready[key]
  control=json.loads(Path(ready['source_preparation_controls']['path']).read_bytes());inputs=json.loads(Path(ready['input_manifest']['path']).read_bytes())
  assert control['passed']==ready['source_controls_passed']==25 and control['new_numeric_or_model_or_counterfactual_execution'] is False
  assert (inputs['selected_allocation_steps'],inputs['recorded_candidate_labels'],inputs['unique_snapshot_objects'],inputs['canonical_snapshot_bytes'])==(66,396,79,8617644)
  for pin in inputs['snapshot_objects'].values():assert ref(pin['path'])==pin
  for pin in inputs['final_committed_prefixes'].values():assert ref(pin['path'])==pin
  assert ready['whole_original_numerical66loop_and_tail_AST_identical'] and ready['original_semantic_ATOL_RTOL']==[1e-8,1e-8]
  assert ready['actual_baseline_numerical_attempts']==0 and ready['requires_specific_first_once_numeric_baseline_authorization'] and not ready['automatic_retry']
  row=next(item for item in rows if item['package']=='F')
  if not operating['evidence_refs'].get('F0080_full66_independent_baseline_complete'):
   row['verified_scope']+=' 已准备0080原事件10全部66步、396候选、79去重快照8617644字节及7组件最终前缀的完整SHA输入；新基线入口保留原冻结66步数值循环与末断言AST，收集器和25准备检查通过。原数值基线尚未执行；准备不等于基线、反事实或GT验收。'
  row['original0080_full66_baseline_preparation']=baseline_pin
  plan['continuation_preparation']['F_original0080_full66_baseline_entry_ready']=baseline_pin
 complete_pin=operating['evidence_refs'].get('F0080_full66_independent_baseline_complete')
 if complete_pin:
  assert ref(complete_pin['path'])==complete_pin
  complete=json.loads(Path(complete_pin['path']).read_bytes())
  for key in ('actual_start','actual_exit','baseline_result','authorization','input_manifest','original_oracles'):
   assert ref(complete[key]['path'])==complete[key]
  assert json.loads(Path(complete['actual_exit']['path']).read_bytes())['exit_code']==0
  assert complete['all66_selections396_candidate_labels18_features_and256_charged_steps_verified']
  assert complete['all7_final_action_roots_original_oracle_verified'] and complete['all79_snapshot_objects_and7_final_prefix_inputs_current_SHA']
  assert complete['original_per_value_ATOL_RTOL']==[1e-8,1e-8]
  assert not complete['actual_search_off_or_GT_control_executed'] and not complete['full_F_H_I_K_A_K_accepted']
  row=next(item for item in rows if item['package']=='F')
  row['verified_scope']+=' 原0080事件10完整66步独立数值基线已按具体一次授权执行并完整SHA读回：396候选各18维特征和目标、256搜索步及7组件最终合法动作在原1e-8标准下通过。原因子资格沿用原报告。局部基线通过不证明恢复关闭反事实或GT收益，共享负载耗时不作正式同资源结论。'
  row['original0080_full66_baseline_complete']=complete_pin
  row['remaining_actions']=[v.replace('对0080原7组件/66步进行独立基线复现后，','0080原7组件/66步独立基线已通过；后续') for v in row['remaining_actions']]
  plan['continuation_preparation']['F_original0080_full66_baseline_complete']=complete_pin
 generated_complete_pin=operating['evidence_refs'].get('F0080_full7_generated_search_control_complete')
 mask_pin=operating['evidence_refs'].get('F0080_prior_active_search_mask_source_preparation')
 if mask_pin:
  assert ref(mask_pin['path'])==mask_pin
  mask_ready=json.loads(Path(mask_pin['path']).read_bytes())
  for key in ('source_mask','integer_controls','preparation_entry','original66_baseline_final_readback'):
   assert ref(mask_ready[key]['path'])==mask_ready[key]
  source_mask=json.loads(Path(mask_ready['source_mask']['path']).read_bytes())
  mask_controls=json.loads(Path(mask_ready['integer_controls']['path']).read_bytes())
  assert mask_controls['passed']==24 and source_mask['prior_active_classes']==3 and source_mask['source_prefixes_classified']==474
  assert not mask_ready['actual_numeric_counterfactual_executed'] and not mask_ready['full_counterfactual_entry_ready']
  assert mask_ready['semantic_ATOL_RTOL']==[1e-8,1e-8] and not mask_ready['full_F_H_I_K_A_K_complete']
  row=next(item for item in rows if item['package']=='F')
  row['verified_scope']+=' 0080搜索控制的来源掩码仅按事件9的3个活跃身份根类和事件10初始快照建立，474既有前缀整数来源及24项控制通过。事件9自身发生过合并，事件10无合并且前175成员保持。掩码只用于搜索激活，最终动作保留共同合法支持和晚期恢复。'+('随后已按具体授权完成下述局部控制及完整读回。' if generated_complete_pin else '当前未执行数值干预，完整7组件控制及单次执行许可尚未完成。')
  row['0080_prior_active_search_mask_preparation']=mask_pin
  plan['continuation_preparation']['F0080_prior_active_search_mask_source_preparation']=mask_pin
 generated_pin=operating['evidence_refs'].get('F0080_full7_generated_search_control_held_ready')
 if generated_pin:
  assert ref(generated_pin['path'])==generated_pin
  generated=json.loads(Path(generated_pin['path']).read_bytes())
  for key in ('execution_contract','entry','collector','generated_operation_fixture_controls','once_authority_controls','original_completed66_baseline_dependency'):
   assert ref(generated[key]['path'])==generated[key]
  assert generated['software_controls']==49 and generated['actual_generated_baseline_control_attempts']==0
  assert generated['requires_specific_once_numeric_control_authorization'] and not generated['automatic_retry']
  assert not generated['full_F_H_I_K_A_K_complete']
  row=next(item for item in rows if item['package']=='F')
  row['verified_scope']+=' 全7组件独立搜索生成器、单次入口、轨迹读回器和SHA收集器保留原49项软件控制及一次授权门槛。'+('真实执行结果见下述完整控制收据，原准备记录中的零次尝试只表示准备当时。' if generated_complete_pin else '真实生成尚未执行；具体授权后先核对原66步选中前后快照SHA、7最终根/前缀及预算，全部一致才进入控制。')+'共享动作空间、晚期恢复及残余覆盖保留，GT/9D/模型和正式成本结论不在本小控制范围。'
  row['0080_full7_generated_control_held_ready']=generated_pin
  plan['continuation_preparation']['F0080_full7_generated_control_held_ready']=generated_pin
 if generated_complete_pin:
  assert ref(generated_complete_pin['path'])==generated_complete_pin
  done=json.loads(Path(generated_complete_pin['path']).read_bytes())
  for pin in done['all8_actual_output_files_full_SHA'].values():assert ref(pin['path'])==pin
  assert done['actual_exit_code']==0 and done['complete66_generated_baseline_raw_SHA_parity']
  assert done['control_full7_shared_budget_and_independent_trace_verified'] and done['unchanged_common_all_supported_action_domain']
  assert done['semantic_ATOL_RTOL']==[1e-8,1e-8] and not done['formal_same_resource_cost_or_full_F_H_I_K_A_K_accepted']
  assert ref(done['authorization']['path'])==done['authorization']
  authority=json.loads(Path(done['authorization']['path']).read_bytes());assert authority['approved'] and authority['direct_human_reply_received'] and authority['attempts']==1 and not authority['automatic_retry']
  scope_pin=operating['evidence_refs']['F0080_control_current_loss_scope'];assert ref(scope_pin['path'])==scope_pin
  scope=json.loads(Path(scope_pin['path']).read_bytes());assert scope['complete_original_collector']==generated_complete_pin
  assert scope['components']['41']['root_differences_in_current_loss_scope']==[16,17] and scope['unchanged_components']==6
  row=next(item for item in rows if item['package']=='F')
  row['verified_scope']+=' 0080事件10全7组件搜索激活控制按一次授权执行、独立读回及8份产物全SHA通过；先生成原66步逐SHA一致基线。两侧256搜索步、6143前缀、额外动作搜索0步，6组件最终动作相同，组件41根667→486，当前损失范围内节点16/17身份根改变。条件模型风险约0.00155209→0，但两侧遗漏上界/模型风险界均为1且无数值证书；不证明GT、9D输出、完整在线恢复关闭或正式同资源收益。'
  row['original0080_full7_control_complete']=generated_complete_pin
  row['remaining_actions']=[v.replace('实际控制、条件9D输出、GT及同资源完整证据仍未完成。','本局部搜索控制已通过；条件9D输出、GT、完整在线恢复关闭和同资源证据仍未完成。') for v in row['remaining_actions']]
  plan['continuation_preparation']['F0080_full7_generated_control_complete']=generated_complete_pin
 selected_state_complete_pin=operating['evidence_refs'].get('F0080_selected9D_pair_complete_readback')
 selected_state_pin=operating['evidence_refs'].get('F0080_selected9D_pair_source_preparation')
 if selected_state_pin:
  assert ref(selected_state_pin['path'])==selected_state_pin
  ready=json.loads(Path(selected_state_pin['path']).read_bytes())
  for key in ('source_inputs','contract','entry','collector','controls','staged_database'):assert ref(ready[key]['path'])==ready[key]
  source=json.loads(Path(ready['source_inputs']['path']).read_bytes())
  assert source['original_observation_count']==261 and len(source['components'])==7
  assert source['source_raw_prefix_factor_cells_equal_and_causal'] and not source['state_or_matrix_or_model_function_called']
  assert ready['software_controls']==24 and ready['actual_real_state_pair_attempts']==0 and ready['specific_human_authorization_required']
  assert not ready['full_F_H_I_K_A_K_accepted']
  row=next(item for item in rows if item['package']=='F')
  if not selected_state_complete_pin:
   row['verified_scope']+=' 原0080事件10的7组件261因果观测、原因子及两侧相同前缀已从合格源库逐单元格核对并提取为3.76MB输入；原冻结fresh-state源码、选中9D输出pair入口和完整收集器及24项软件控制准备完成，尚未重算9D或读取GT。此前全7控制明确排除9D，本次pair仍需独立一次授权，未增加数值或完整序列资格。'
  row['selected9D_pair_source_preparation']=selected_state_pin
  plan['continuation_preparation']['F0080_selected9D_pair_source_preparation']=selected_state_pin
 if selected_state_complete_pin:
  assert ref(selected_state_complete_pin['path'])==selected_state_complete_pin
  done=json.loads(Path(selected_state_complete_pin['path']).read_bytes())
  assert done['kind']=='F0080_selected9D_pair_full_output_SHA_readback_v1'
  assert len(done['all6_output_files_full_SHA'])==6
  for pin in done['all6_output_files_full_SHA'].values():assert ref(pin['path'])==pin
  for key in ('contract','authorization','collector'):
   pin=done[key];assert ref(pin['path'])==pin
  authority=json.loads(Path(done['authorization']['path']).read_bytes())
  assert authority['approved'] and authority['direct_human_reply_received'] and authority['attempts']==1 and not authority['automatic_retry']
  assert authority['scope']=='F0080_event10_original_selected_action_fresh9D_pair_once'
  assert done['baseline_original_all7_outputs_within1e8'] and done['staged_original_cell_database_and_oracle_current_SHA']
  result_pin=done['all6_output_files_full_SHA']['result.json'];result=json.loads(Path(result_pin['path']).read_bytes())
  assert result['comparison']==done['comparison'] and result['original_ATOL_RTOL']==[1e-8,1e-8]
  baseline=json.loads(Path(done['all6_output_files_full_SHA']['baseline-original-output-parity.json']['path']).read_bytes())
  assert baseline['all_original_event10_predictions_passed'] and baseline['ATOL']==baseline['RTOL']==1e-8
  assert not done['full_F_H_I_K_A_K_accepted'] and not done['new_model_GT_or_search']
  row=next(item for item in rows if item['package']=='F');count=len(done['comparison']['changed_common_above_original_tolerance'])
  row['verified_scope']+=' 另项获批0080事件10选中9D输出对照已完整执行并6产物SHA读回；原7组件261观测独立fresh-history重算先复现24个原输出，最大绝对误差约2.57e-12，保持1e-8容差。控制侧仍24个相同track，其中'+str(count)+'个共同track的状态输出超出原容差，最大分量差约0.007295（速度分量）；此为固定搜索选择的局部条件状态影响，不是GT改善、完整在线回放干预或正式成本结论。'
  row['selected9D_pair_complete']=selected_state_complete_pin
  row['remaining_actions']=[v.replace('条件9D输出、GT、完整在线恢复关闭和同资源证据仍未完成。','本局部选中9D输出对照已完成；GT、完整在线恢复关闭和同资源证据仍未完成。') for v in row['remaining_actions']]
  plan['continuation_preparation']['F0080_selected9D_pair_complete']=selected_state_complete_pin
 routing_pin=operating['evidence_refs'].get('F0080_posthoc_frame_source_metadata')
 if routing_pin:
  assert ref(routing_pin['path'])==routing_pin
  routing=json.loads(Path(routing_pin['path']).read_bytes())
  assert routing['kind']=='F0080_posthoc_source_side_frame_and_clock_metadata_join_v1'
  for key in ('auditor','qualified_state_pair','staged_database','verified_original_inventory','inventory_readback','input_manifest','original_frozen_clock_source','failed_image_only_checker_preserved'):
   pin=routing[key];assert ref(pin['path'])==pin
  for pin in routing['side_metadata'].values():assert ref(pin['path'])==pin
  assert routing['qualified_state_pair']==selected_state_complete_pin
  assert routing['all261_original_observations_unique_side_sequence_and_integer_time_join']
  assert routing['all261_information_timestamps_exact_original_max_image_pointcloud']
  assert len(routing['observation_joins'])==261
  assert routing['source_side_mapping']=={'0':'vehicle-side','1':'infrastructure-side'}
  assert routing['unique_exact_output_reference_side']=='vehicle-side'
  candidates=routing['same_named_frame_candidates'];correct=[v for v in candidates if v['same_sequence'] and v['exact_output_reference_time']]
  assert len(correct)==1 and correct[0]['side']=='vehicle-side' and correct[0]['sequence']=='0080'
  assert correct[0]['frame_id']==routing['output_frame']['frame_id']=='014589'
  assert not any(routing[k] for k in ('source_labels_or_calibration_matrix_contents_opened','GT_objects_or_matching_or_metric_or_new_state_computation','archive4GB_or_full_raw106535_files_rehashed','full_F_H_I_K_A_K_accepted'))
  plan['continuation_preparation']['F0080_posthoc_frame_source_metadata']=routing_pin
  row=next(item for item in rows if item['package']=='F');row['posthoc_source_metadata']=routing_pin
  row['verified_scope']+=' 后续GT来源仅完成元数据准备：261条原观测唯一端/序列/点云时间匹配；信息时刻全部与原冻结max(图像,点云)规则一致。输出014589精确对应0080车端点云时刻；同号基础设施帧属于0082及另一时刻，不能混用。未读取标签或变换矩阵内容、未执行GT/指标或新状态计算；原图像时间单独匹配假设失败已保留，后续世界坐标/类别/ROI/评价协议仍须准入。'
 joint_GT_pin=operating['evidence_refs'].get('F0080_joint_GT_asset_and_legacy_baseline_source')
 if joint_GT_pin:
  assert ref(joint_GT_pin['path'])==joint_GT_pin
  source=json.loads(Path(joint_GT_pin['path']).read_bytes())
  assert source['kind']=='F0080_joint_GT_asset_and_existing_baseline_diagnostic_source_binding_v1'
  for key in ('auditor','posthoc_metadata_source','qualified_selected_state_pair','raw_joint_GT_archive_current_complete_SHA','original_all140659_members_readback','original_archive_byte_receipt','existing_baseline_GT_diagnostic','original_index','exact_original_diagnostic_reader_source_recovered'):
   pin=source[key];assert ref(pin['path'])==pin
  assert source['qualified_selected_state_pair']==selected_state_complete_pin and source['posthoc_metadata_source']==routing_pin
  legacy=json.loads(Path(source['existing_baseline_GT_diagnostic']['path']).read_bytes())
  assert legacy['reader_sha256']==source['exact_original_diagnostic_reader_source_recovered']['sha256']
  assert legacy['index_sha256']==source['original_index']['sha256']
  event=source['original_event10_diagnostic'];assert event==next(v for s in legacy['results'] if s['sequence']=='0080' for v in s['events'] if v['event']==10)
  assert source['exact_baseline_prediction_commit_matches'] and event['frame']=='014589'
  pair=source['original_joint_frame_pair'];assert pair['vehicle_sequence']==pair['infrastructure_sequence']=='0080' and pair['vehicle_frame']=='014589' and pair['infrastructure_frame']=='014225'
  assert source['raw_GT_label_and_pose_JSON_objects_not_parsed'] and source['original_dependency_hashes_not_recorded_by_legacy_report']
  assert source['legacy_ROI_observation_not_fresh_ROI_or_control_quality_qualification'] and source['prior_full_report_is_diagnostic_not_native_metrics']
  assert not any(source[k] for k in ('changed_track_present_in_original_car50m_diagnostic_population','new_GT_matching_or_metric_or_transform_execution','GT_control_quality_or_causal_gain_proven','full_F_H_I_K_A_K_accepted'))
  assert source['formal_primary_metric_gain_not_inferred']
  plan['continuation_preparation']['F0080_joint_GT_asset_and_legacy_baseline_source']=joint_GT_pin
  row=next(item for item in rows if item['package']=='F');row['joint_GT_asset_and_legacy_baseline_source']=joint_GT_pin
  row['verified_scope']+=' 原始SPD联合GT归档234358463字节完整SHA匹配既有140659成员审计；合作标注使用车端LiDAR坐标/点云时刻，0080车端014589配对基础设施014225。旧全train几何诊断的原入口源码已恢复至完整登记SHA、索引SHA与本事件基线预测commit匹配；变化car track未出现在其50m ROI集合。该旧报告未逐项登记导入依赖，亦非原生指标或控制评价，故只作来源/范围线索，不能据此宣称主指标收益；未解析原GT或位姿对象、未新做GT变换/匹配。'
 GT_complete_pin=operating['evidence_refs'].get('F0080_fixed_output_GT_geometry_complete')
 GT_ready_pin=operating['evidence_refs'].get('F0080_fixed_output_GT_geometry_held_preparation')
 if GT_ready_pin:
  assert ref(GT_ready_pin['path'])==GT_ready_pin
  ready=json.loads(Path(GT_ready_pin['path']).read_bytes())
  assert ready['kind']=='F0080_fixed_output_joint_GT_geometry_held_preparation_v1'
  for key in ('contract','inputs','entry','collector','common','software_controls'):
   pin=ready[key];assert ref(pin['path'])==pin
  contract=json.loads(Path(ready['contract']['path']).read_bytes())
  assert contract['inputs']==ready['inputs'] and contract['semantic_ATOL_RTOL']==[1e-8,1e-8]
  for pin in contract['code'].values():assert ref(pin['path'])==pin
  inputs=json.loads(Path(ready['inputs']['path']).read_bytes())
  for pin in inputs['assets'].values():assert ref(pin['path'])==pin
  assert inputs['assets']['qualified_selected_pair']==selected_state_complete_pin
  assert inputs['legacy_car_family_mapping']==['Car','Truck','Van','Bus']
  assert inputs['original_strict_ROI_m']==50 and inputs['original_strict_XY_match_m']==2
  assert inputs['expected_original_ROI_counts']=={'predictions':8,'GT':3}
  controls=json.loads(Path(ready['software_controls']['path']).read_bytes())
  assert controls['passed']==ready['software_checks']==37
  assert controls['real_GT_labels_or_pose_objects_not_loaded'] and controls['real_diagnostic_or_state_or_model_or_search_not_executed']
  assert ready['prior_selected9D_grant_excluded_GT'] and not ready['specific_human_authority_received']
  assert not ready['actual_full_F_H_I_K_A_K_accepted'] and not contract['automatic_retry']
  plan['continuation_preparation']['F0080_fixed_output_GT_geometry_held_preparation']=GT_ready_pin
  row=next(item for item in rows if item['package']=='F');row['fixed_output_GT_diagnostic_preparation']=GT_ready_pin
  if not GT_complete_pin:
   row['verified_scope']+=' 已准备固定两侧24输出的单帧合作GT几何对照入口、完整收集器和37项合成/授权拒绝检查：原始Car/Truck/Van/Bus诊断映射、严格50m ROI与XY<2m不变，先复现旧基线8预测/3GT及匹配，再比较控制；独立矩阵变换及Fraction子集DP校验原精确流匹配。准备阶段未加载真实GT/位姿对象或执行真实对照；另项授权及原资源/来源准入仍为门槛，非正式原生/速度真值/时间身份指标。'
 if GT_complete_pin:
  assert ref(GT_complete_pin['path'])==GT_complete_pin
  done=json.loads(Path(GT_complete_pin['path']).read_bytes())
  assert done['kind']=='F0080_fixed_output_joint_GT_geometry_full_SHA_readback_v1'
  assert len(done['all6_output_files_full_SHA'])==6
  for value in done['all6_output_files_full_SHA'].values():assert ref(value['path'])==value
  for key in ('contract','authorization','collector'):assert ref(done[key]['path'])==done[key]
  grant=json.loads(Path(done['authorization']['path']).read_bytes());contract=json.loads(Path(done['contract']['path']).read_bytes())
  assert grant['approved'] and grant['direct_human_reply_received'] and grant['attempts']==1 and not grant['automatic_retry']
  assert grant['scope']=='F0080_event10_fixed_outputs_joint_GT_geometry_diagnostic_once' and grant['contract_SHA']==done['contract']['sha256']
  assert contract['semantic_ATOL_RTOL']==[1e-8,1e-8] and contract['original_classes_and_strict50m_ROI_and_strict2m_XY_match']
  assert done['original_legacy_baseline_1e8_reproduced'] and done['independent_transform_and_exact_assignment_checks']
  assert done['baseline_summary']==done['control_summary'] and done['baseline_match_count']==done['control_match_count']==1 and done['same_match_identity_pairs']
  assert done['baseline_summary']['ROI_prediction_count']==8 and done['baseline_summary']['ROI_GT_count']==3
  assert len(done['changed_output_tracks_ROI'])==1
  assert all(not v[side]['in_legacy_car50m_ROI'] and v[side]['ego_XY_distance_m']>50 for v in done['changed_output_tracks_ROI'].values() for side in ('baseline','control'))
  assert not done['native_metrics_velocity_truth_or_identity_recovery_gain'] and not done['full_F_H_I_K_A_K_accepted']
  row=next(item for item in rows if item['package']=='F');row['fixed_output_GT_geometry_complete']=GT_complete_pin
  row['verified_scope']+=' 0080事件10固定输出合作GT几何对照按单独授权完成并读回全部6产物SHA。原1e-8基线复现、独立矩阵变换和精确Fraction匹配校验通过；两侧原50m ROI均8预测/3GT、1对匹配，匹配对象及距离和完全相同。唯一9D变化轨迹距自车约61.08m，在原ROI外；本控制没有ROI内几何改善证据，不能证明原生指标、速度真值或连续身份收益。'
  row['remaining_actions'].append('保留固定0080事件10的ROI内几何不变结果；完整在线因果、原生序列指标、速度真值/身份及隔离同资源证据仍须按原协议独立完成。')
  plan['continuation_preparation']['F0080_fixed_output_GT_geometry_complete']=GT_complete_pin
 downstream_pin=operating['evidence_refs'].get('teacher1337_source_aware17_downstream_consumers_ready')
 if downstream_pin:
  assert ref(downstream_pin['path'])==downstream_pin
  downstream=json.loads(Path(downstream_pin['path']).read_bytes())
  for key in ('reader','adapter_source_proof','controls','current_source17_gate'):
   assert ref(downstream[key]['path'])==downstream[key]
  assert json.loads(Path(downstream['controls']['path']).read_bytes())['passed']==19
  for adapter in downstream['adapters']:
   assert ref(adapter['original_entry']['path'])==adapter['original_entry'] and ref(adapter['new_entry']['path'])==adapter['new_entry']
   assert adapter['all_source_authority_predecessor_resource_and_once_launch_body_bytes_unchanged']
  assert downstream['actual_new_storage_attempts']==0 and downstream['all12_new_series_attempt_slots_unused'] and not downstream['actual_new_numeric_or_transfer_execution']
  plan['continuation_preparation']['teacher1337_source_aware17_downstream_consumers_ready']=downstream_pin
 model_registry_pin=operating['evidence_refs'].get('BC_existing_six_models_current_weight_registry')
 if model_registry_pin:
  assert ref(model_registry_pin['path'])==model_registry_pin
  models=json.loads(Path(model_registry_pin['path']).read_bytes())
  assert len(models['current_models'])==6 and len({r['model_sha256'] for r in models['current_models']})==6
  assert models['row_totals_across_seed_instances']==dict(spd=677744,v2v4real=2364754)
  assert not models['new_training_forward_or_teacher_execution'] and not models['all_G_H_methods_and_B_C_complete']
  for item in models['current_models']:
   assert ref(item['current_checkpoint']['path'])==item['current_checkpoint']
   flags=item['metadata_flags_preserved'];assert flags['exact_joint_nll'] is False and flags['local_partial_label_objective'] is True and flags['paper_eligible'] is False
  for value in models['source_bridges'].values():assert ref(value['path'])==value
  c=next(item for item in rows if item['package']=='C')
  c['verified_scope']+=' 六份checkpoint与原权重字节已重新对照：SPD归档全部注册成员与V2V权重均保持原SHA，可按相同来源/输入合同复用既有数值资格，不因验收尚在途重复训练。保留local_partial_label_objective=true、exact_joint_nll=false、paper_eligible=false及各自严格选择标志；数值前向一致不等于精确联合NLL、概率校准保证或全正式路径资格。'
  c['current_six_model_registry']=model_registry_pin
  row=next(item for item in rows if item['package']=='B')
  row['verified_scope']+=' V2V三种子train/official_test六组合的原运动合同/模型摘要与当前身份模型缓存manifest引用一致，原未匹配速度为总体先验而非观测零速度；本轮仅复用原协方差报告，未重算大缓存或拟合。3986测试帧/种子、三种子共11958帧实例的口径分别保留，不当作11958个独立测试帧。'
  plan['continuation_preparation']['BC_existing_six_models_current_weight_registry']=model_registry_pin
 fixed_pair_pin=operating['evidence_refs'].get('BC_existing_train_fixed_pair_current_model_join')
 if fixed_pair_pin:
  assert ref(fixed_pair_pin['path'])==fixed_pair_pin
  paired=json.loads(Path(fixed_pair_pin['path']).read_bytes())
  assert paired['current_model_registry']==model_registry_pin
  assert ref(paired['original_inventory']['path'])==paired['original_inventory']
  assert (paired['cohort_count'],paired['sequence_receipt_count'],paired['same_input_seed_sequence_pairs'])==(6,276,138)
  assert (paired['unique_train_sequences'],paired['unique_schedule_events'],paired['three_seed_row_instances'])==(46,7445,677744)
  for pin in paired['current_checkpoints']+paired['all_original_sequence_receipt_files']:assert ref(pin['path'])==pin
  assert len(paired['paired_sequences'])==138 and len(paired['compared_context_fields'])==13
  for pair in paired['paired_sequences']:
   contexts=[json.loads(Path(pair[key]['path']).read_bytes())['runtime_raw_cache203_context'] for key in ('Top1_receipt','K4_receipt')]
   assert all({key:context[key] for key in paired['compared_context_fields']}==pair['common_recorded_input_model_context'] for context in contexts)
   assert all(context['scope']=='original supplied paired train schedule' and context['atol']==context['rtol']==1e-8 and not context['GT_read'] and not context['test_read'] for context in contexts)
  assert paired['same_recorded_inputs_per_seed_between_K1_and_K4'] and paired['current_checkpoint_and_model_match_all6'] and paired['all_receipt_bytes_match_original_registry']
  assert not any(paired[key] for key in ('new_numerical_or_model_or_training_execution','fresh_numerical_acceptance','formal_G_H_or_I_accepted','B_C_complete','full_A_K_complete'))
  c=next(item for item in rows if item['package']=='C')
  c['verified_scope']+=' 当前SPD三种子模型已与Top1/K4六个原train组合逐来源联接：276份收据SHA保持一致，138组种子/序列配对的13项输入与模型上下文字段完全相同。复用原46序列、7445事件范围，不为重新登记模型而重复拟合或数值验收；677744为三种子行实例合计。正式val/test、当前完整运行时及隔离资源重复仍须各自完整资格。'
  c['existing_train_fixed_pair_current_model_join']=fixed_pair_pin
  plan['continuation_preparation']['BC_existing_train_fixed_pair_current_model_join']=fixed_pair_pin
 source_figure_pin=operating['evidence_refs'].get('F0080_recorded_source_chain_vector_figure')
 if source_figure_pin:
  assert ref(source_figure_pin['path'])==source_figure_pin
  source_figure=json.loads(Path(source_figure_pin['path']).read_bytes())
  for key in ('PDF','PNG','source_data','caption','renderer'):
   assert ref(source_figure[key]['path'])==source_figure[key]
  assert source_figure['all66_charges_belong_to_component41'] and source_figure['first_four_proposals194_plus_later_refinement62_equals256']
  assert source_figure['rendered_PNG_visually_reviewed'] and source_figure['no_text_clipping_or_overlap_observed']
  assert not source_figure['new_numeric_or_counterfactual_or_model_execution'] and not source_figure['scientific_or_full_F_H_I_K_A_K_acceptance']
  row=next(item for item in rows if item['package']=='F')
  row['verified_scope']+=' 0080来源链已导出矢量图及PNG并视觉核验，明确33已存前缀+142旧历史重建+13新增节点；完整66条实际都选择组件41，前4提案194步、后62细化同属该组件，共256步，不能把62步写成其他组件工作。图保留probe模型界1→1/target0及无独立因果/GT结论边界。'
  row['0080_recorded_source_vector_figure']=source_figure_pin
  plan['continuation_preparation']['F0080_recorded_source_chain_vector_figure']=source_figure_pin
 manuscript_pin=operating['evidence_refs'].get('recovery_provenance_manuscript_complete_readback')
 if manuscript_pin:
  assert ref(manuscript_pin['path'])==manuscript_pin
  manuscript=json.loads(Path(manuscript_pin['path']).read_bytes())
  for key in ('source_preparation','supplement_source','PDF','prior_main_source','prior_main_PDF','control_complete_readback','control_current_loss_scope_readback'):
   assert ref(manuscript[key]['path'])==manuscript[key]
  assert manuscript['PDF_pages']==9 and manuscript['all_pages_rendered_and_visually_reviewed']
  assert manuscript['unchanged_main_source_and_PDF'] and manuscript['no_overfull_or_undefined_reference_warnings']
  assert manuscript['includes_new_qualified_local_search_control'] and not manuscript['manuscript_edit_experimental_execution'] and not manuscript['full_A_K_or_publication_ready']
  row=next(item for item in rows if item['package']=='K')
  row['verified_scope']+=' 版本化9页补充稿已纳入0002延后输出来源及0080原66步/全7组件控制，完整编译、逐页视觉和归档成员SHA检查通过；主文源码/PDF保持原字节，未新增主表/GT指标或完整论文资格。'
  row['current_recovery_provenance_supplement']=manuscript_pin
  plan['continuation_preparation']['recovery_provenance_manuscript_complete_readback']=manuscript_pin
 long_current_pin=operating['evidence_refs'].get('Long_SCOPE_bounded_current_primary_and_namesake_recheck')
 if long_current_pin:
  assert ref(long_current_pin['path'])==long_current_pin
  current_long=json.loads(Path(long_current_pin['path']).read_bytes())
  assert len(current_long['three_namesake_repository_README_results'])==3
  for candidate in current_long['three_namesake_repository_README_results']:
   assert ref(candidate['README']['path'])==candidate['README'] and candidate['does_not_match_target_paper']
  assert not current_long['actual_author_Long_SCOPE_implementation_or_weights_acquired'] and not current_long['model_or_metric_execution']
  assert current_long['negative_search_not_exhaustive_absence_proof'] and current_long['original_native_protocol_lock_not_replaced']
  plan['continuation_preparation']['Long_SCOPE_bounded_current_primary_and_namesake_recheck']=long_current_pin
 assert operating['kind']=='recover_before_fuse_publication_operating_plan_v1'
 assert operating['scope_packages']==list('ABCDEFGHIJK')
 assert not operating['goal_complete'] and not operating['publication_evidence_ready']
 categories={'in_progress','authorized_ready','needs_authorization','resource_or_dependency_wait','completed'}
 for value in operating['evidence_refs'].values():
  assert ref(value['path'])==value
 refresh_operating_coverage_markdown(operating)
 old_by_id={item['id']:dict(item) for item in queue}
 current=[]
 for override in operating['operating_queue']:
  assert override['category'] in categories
  item=dict(old_by_id.get(override['id'],{}));item.update(override)
  current.append(item)
 current_ids={item['id'] for item in current}
 history=[dict(item,operational_status='historical_not_active') for item in queue if item['id'] not in current_ids]
 for item in list(current):
  if item.get('state')=='completed_full_SHA_readback':
   history.append(dict(item,operational_status='historical_complete_not_active'))
   current.remove(item)
 plan['operating_plan_ref']=ref(path)
 plan['operating_plan_markdown_ref']=ref(P/'operating-plan-current.md')
 plan['operating_snapshot']=operating['current_snapshot']
 plan['goal_levels']=operating['goal_levels']
 plan['dependency_stages']=operating['dependency_stages']
 plan['release_unit']=operating['release_unit']
 plan['shortest_dependency_path']=operating['shortest_dependency_path']
 plan['management_rules']=operating['management_rules']
 plan['resource_policy']=operating.get('resource_policy',{})
 plan['execution_history']=history
 plan['operating_evidence_refs']=operating['evidence_refs']
 runtime=plan['runtime_summary']
 interruptions=json.loads(Path(operating['evidence_refs']['local_interruption']['path']).read_bytes())
 remote=json.loads(Path(operating['evidence_refs']['rank7_remote_terminal']['path']).read_bytes())
 runtime['local_process_interruptions']=interruptions
 runtime['rank7_remote_terminal_observation']=remote
 for key in ('teacher3407_0056_interruption_resolution', 'teacher1337_rank7_cause_review',
             'teacher3090_current_internal_progress', 'teacher3407_optimized_linux_dispatch',
             'priority_actual_source_aware_consumer'):
  if key in operating['evidence_refs']:
   evidence=operating['evidence_refs'][key]
   runtime[key]=dict(evidence=evidence,observation=json.loads(Path(evidence['path']).read_bytes()))
 teacher_progress=runtime.get('teacher3090_current_internal_progress',{}).get('observation',{})
 if teacher_progress:
  # A replaced attempt must not inherit the predecessor's task or CPU route.
  runtime['teacher3407_historical_observation']=runtime.get('teacher3407')
  runtime['teacher3407']=teacher_progress
  for item in current:
   if item['id'] in ('keep_teacher3407','teacher3407_optimized_replacement'):
    item['task']=teacher_progress['task_id']
    item['route']=teacher_progress.get('last_worker','worker not verified')
    item['parallel_sequences']=operating['current_snapshot']['teacher3407'].get('parallel_sequences')
 prior=runtime.get('source_transfer')
 runtime['source_transfer']={
  'state':'failed_source_readback_preserved',
  'actual_remote_exit_code':1,'remote_terminal_BJT':'2026-10-29T20:07:53.343+08:00',
  'remote_terminal_evidence':operating['evidence_refs']['rank7_remote_terminal'],
  'historical_observation':prior,'local_actual_exit_receipt_available':False,
  'failure_cause':None,'full_archive_SHA_complete':False,'numeric_use_admitted':False,
  'automatic_retry':False,'automatic_next_rank':False}
 source_item=next((item for item in current if item['id']=='source_remaining23'),None)
 if source_item and source_item.get('state')=='rank7_complete_rank4_first_authorized_source_read_running':
  live_ref=source_item['execution_evidence'];assert ref(live_ref['path'])==live_ref
  live=json.loads(Path(live_ref['path']).read_bytes())
  batches=operating['current_snapshot']['source_batches']
  completed_ref=batches['rank7_latest_evidence'];assert ref(completed_ref['path'])==completed_ref
  runtime['source_transfer']={
   'state':source_item['state'],'evidence':live_ref,'current_observation':live,
   'completed_rank7_source_readback':completed_ref,
   'historical_failed_attempt':runtime['source_transfer'],
   'active_rank':4,'active_rank_full_archive_SHA_complete':False,
   'numeric_use_admitted':False,'automatic_retry':False,'automatic_next_rank':False}
 if source_item and source_item.get('state')=='rank7_authorized_observed_retry_streaming':
  live_ref=source_item['execution_evidence'];assert ref(live_ref['path'])==live_ref
  live=json.loads(Path(live_ref['path']).read_bytes())
  samples=live.get('last_archive_samples',[])
  runtime['source_transfer']={
   'state':source_item['state'],'evidence':live_ref,'current_observation':live,
   'historical_failed_attempt':runtime['source_transfer'],
   'compressed_archive_bytes':samples[-1]['compressed_bytes'] if samples else None,
   'actual_current_attempt_exit_code':live.get('records',{}).get('actual-exit.json',{}).get('actual_SSH_exit_code'),
   'full_archive_SHA_complete':False,'numeric_use_admitted':False,
   'automatic_retry':False,'automatic_next_rank':False}
 if source_item and source_item.get('state')=='all5_complete_original_source_SHA_readback_no_numeric_admission':
  pin=source_item['execution_evidence'];assert ref(pin['path'])==pin
  complete=json.loads(Path(pin['path']).read_bytes())
  assert complete['complete_groups']==complete['total_groups']==5
  assert complete['sequences']==23 and complete['selected_original_files']==161
  assert complete['all5_registered_artifact_size_SHA_refreshed']
  runtime['source_transfer']={
   'state':source_item['state'],'evidence':pin,'current_observation':complete,
   'historical_failed_attempt':runtime['source_transfer'],
   'actual_current_attempt_exit_code':0,'full_archive_SHA_complete':True,
   'all_selected_original_member_SHA_readback_complete':True,
   'numeric_use_admitted':False,'automatic_retry':False,'automatic_next_rank':False}
 five=runtime.get('teacher3407_local_five_scope_supplement')
 runtime['teacher3407_local_five_scope_supplement']={
  'state':'interrupted_unknown','sequence_id':'0056','missing_PID':28285,
  'evidence':operating['evidence_refs']['local_interruption'],
  'historical_observation':five,'last_actual_progress_at':'2026-10-29T20:05:53.329408+08:00',
  'last_actual_state_count':31440,'final_wall_seconds':None,'final_CPU_seconds':None,
  'actual_exit_code':None,'failure_cause':None,'automatic_retry':False}
 five_item=next((item for item in current if item['id']=='teacher3407_five_scope_supplement'),None)
 if five_item and five_item.get('execution_evidence'):
  live_ref=five_item['execution_evidence'];assert ref(live_ref['path'])==live_ref
  live=json.loads(Path(live_ref['path']).read_bytes())
  runtime['teacher3407_local_five_scope_supplement']={
   'state':five_item['state'],
   'active_sequence_ids':[row['sequence_id'] for row in live.get('active',[])],
   'evidence':live_ref,
   'current_observation':live,'next':five_item['next'],
   'historical_interrupted_attempt':runtime['teacher3407_local_five_scope_supplement'],
   'automatic_retry':False}
 launch_path=Path(operating['dynamic_observation_paths']['teacher3407_0087_report_control'])
 if launch_path.exists():
  launch=json.loads(launch_path.read_bytes())
  runtime['teacher3407_0087_report_control']=dict(launch,evidence=ref(launch_path))
  control=next(item for item in current if item['id']=='teacher3407_structure_control')
  control.update(state=launch['state'],attempt_evidence=ref(launch_path),
    authority='direct human report-repair once approved and consumed; no repeat approval',
    next='完整收集同机原版与候选结果、SHA和端到端耗时；不得将运行或来源预检视为优化合格。')
  # Explicit terminal flags, not a platform state or file existence, close this control.
  if launch.get('numerical_complete') and launch.get('independent_readback_complete'):
   history.append(dict(control,operational_status='historical_complete_not_active'))
   current.remove(control)
 queue[:]=current
 plan['execution_queue']=queue
 plan['operating_queue']=queue
 # Leave historical input documents intact; this is the current operational view.
 d=next(row for row in rows if row['package']=='D')
 d['preparation_history_verified_scope']=d['verified_scope']
 d['verified_scope']=('teacher1337六项检查及因子完整合格{sequences}/{total}，{events}事件、{labels}标签、{factors}因子行；'.format(**qualified1337)
  +'teacher3407完整六项覆盖仍以当前同库同源汇合证据为准。1337完整因子总数229212，3407为223355，不能套用2027。')
 d['preparation_history_remaining_actions']=d['remaining_actions']
 d['remaining_actions']=[
  '保持已通过Linux准入并完成切换的3090八进程验收；同一任务真实计数增长时等待原终态，完整收集后与原五项、原因子同库同源汇合，不重复切换。',
  '3407保留0087完整结果，逐序列收口3090目标/轨迹及原因子，并补齐尚缺的原五项独立检查。',
  '1337保留10/46完整结果；rank7来源异常退出先保存查因，剩余36按原输入、来源和具体授权完成。',
  '逐序列连接原六项、因子、数据库和生产来源；准备和来源通过不计完整数值覆盖。',
  '实现并运行原48条件的显式混合来源合同映射与冻结训练/导出接口；旧单来源gate原样保留，不伪称原表达式直接接纳混合来源。',
  '按数据集、种子、支持域完整链放行priority训练和独立排序/动作接入，不等待其他无依赖链。']
 optimized=next((item for item in current if item['id']=='teacher3407_optimized_replacement'),None)
 if optimized and optimized.get('state') in ('Linux_qualified_old_stopped_new8_resource_admitted_and_recomputing','optimized8_all_sequences_internal_counts_advancing'):
  d['remaining_actions'][0]='保持已准入的新3090八进程任务，按实际标签/树/CPU增量和完整报告收口剩45序列；已通过的Linux对照、读回与旧任务切换不再当待办。'
 five_count=operating['current_snapshot']['teacher3407']['five_scope_sequences']
 five_total=operating['current_snapshot']['teacher3407']['total_sequences']
 d['remaining_actions'][1]='3407保留0087完整结果；原五项已完整读回'+str(five_count)+'/'+str(five_total)+'，尚余'+str(five_total-five_count)+'序列。目标/轨迹、原五项与原因子须同库同源汇合，不把单项覆盖当完整六项。'
 if five_item:
  d['remaining_actions'][1]+=' 当前执行：'+five_item['next']
 if source_item and source_item.get('category')=='in_progress':
  d['remaining_actions'][2]=('1337保留{sequences}/{total}完整数值结果；'.format(**qualified1337)
   +source_item['next']+' 其余{remaining}序列按已记录系列授权和各项前驱、来源、资源门槛推进；新失败不自动重试。'.format(**qualified1337))
 elif source_item and source_item.get('category')=='completed':
  d['remaining_actions'][2]=('1337保留{sequences}/{total}完整数值结果；五组来源23序列161文件完整SHA已收口。'.format(**qualified1337)
   +'余{remaining}序列按已记录系列授权、存储准备、串行前驱及重新资源/输入准入完成原六项和因子；来源通过不替代数值验收。'.format(**qualified1337))
 consumer=operating['current_snapshot'].get('priority_actual_consumer',{})
 if consumer.get('offline_controls_passed')==49:
  d['remaining_actions'][4]='实际混合来源consumer及49项离线控制/独立代码审查已完成；仍须真实46序列完整证据、原48条件语义、Linux准入和训练/导出实际执行，不再重复实现相同准备层。'
 i=next(row for row in rows if row['package']=='I')
 i['depends_on']=['D'];i['completion_depends_on']=['G','H']
 i['stages']=operating['dependency_stages']
 timing_pin=operating['evidence_refs'].get('I_complete_event_timing_readback_candidate')
 if timing_pin:
  assert ref(timing_pin['path'])==timing_pin
  timing=json.loads(Path(timing_pin['path']).read_bytes())
  assert timing['kind']=='I_event_timing_additive_readback_candidate_ready_v1'
  for key in ('entry','controls','test_log','source_contract'):
   assert ref(timing[key]['path'])==timing[key]
  assert timing['software_test_groups_passed']==10 and timing['actual_CLI_software_fixture_passed']
  assert not any(timing[k] for k in ('actual_replay_or_model_or_GT_execution','live_tasks_changed','full_I_or_A_K_accepted','formal_timing_campaign_started'))
  contract=json.loads(Path(timing['source_contract']['path']).read_bytes())
  for pin in [contract['existing_latency_helper'],*contract['measurement_source_definitions'].values(),*contract['other_existing_measurement_paths'].values()]:
   assert ref(pin['path'])==pin
  plan['continuation_preparation']['I_complete_event_timing_readback_candidate']=timing_pin
  i['timing_readback_candidate']=timing_pin
  i['timing_readback_scope']='完整逐事件计时的SHA/顺序读回、p99及重复统计候选已通过10组软件检查；不更改既有回放。不将step耗时和当进程墙钟、CPU或端到端吞吐；正式隔离重复、完整内存与重算成本仍未验收。'
 for letter in ('G','H'):
  next(row for row in rows if row['package']==letter)['depends_on_stages']=['I0']
 r1=next(v for v in phases if v['id']=='R1')
 r1['actions']=[
  d['remaining_actions'][0],
  d['remaining_actions'][1],
  d['remaining_actions'][2],
  '0056与rank7历史失败证据保留，历史原因未知不覆盖当前新尝试；新失败不自动重试或推进下一rank。',
  '逐数据集/种子/支持域完成原六项与因子；原始来源SHA不替代数值结果。',
  'A100物理空闲和准入通过后执行2027已批准一次完整验收，保留6份已合格结果。']
 r1['eta']='未知；未取得完整阶段样本时不外推，历史失败耗时不计入新尝试'
 r3=next(v for v in phases if v['id']=='R3')
 r3['actions']=['按合格完整链进行priority train/holdout选择与独立NumPy排序。','I0：仅在train选择原支持范围内的资源与配置，冻结正式G/H的输入、模型、预算及参数。']
 r3['exit'].append('I0冻结先于G/H正式主表与消融，不用测试结果选参数')
 r5=next(v for v in phases if v['id']=='R5')
 r5['actions'][0]='I1：冻结后每配置至少3次正式隔离成本测量，使用同硬件/线程/预热合同，包含全部成本。'
 plan['current_pending_authorization_ids']=[v['id'] for v in queue if v['category']=='needs_authorization']
 assert len(rows)==11 and len(phases)==6
 assert 'mainforest2027' in {item['id'] for item in queue}
 return operating

def render_operating_plan(plan, rows, phases):
 """Concise current view; legacy preparations remain machine-readable history."""
 runtime=plan['runtime_summary'];snapshot=plan['operating_snapshot']
 teacher_snapshot=snapshot['teacher3407']
 qualified1337=teacher1337_qualified_counts(json.loads(Path(plan['operating_plan_ref']['path']).read_bytes()))
 current_by_id={item['id']:item for item in plan['operating_queue']}
 source_current=runtime.get('source_transfer',{})
 source_text=current_by_id.get('source_remaining23',{}).get('state','本轮未核实')
 source_batches=snapshot['source_batches']
 lines=['# Recover Before Fuse：当前执行与论文收口计划','',
  '生成：'+plan['at']+'。运行观察更新：'+snapshot.get('observations_updated_at',snapshot['observed_at'])+'；覆盖计数基准：'+snapshot.get('acceptance_count_reference_time',snapshot['observed_at'])+'。每条证据保留自己的采样时间，完整A–K尚未完成。','',
  '[持久运营计划]('+plan['operating_plan_markdown_ref']['path']+') · [机器可读运营计划]('+plan['operating_plan_ref']['path']+')','',
  '## 三层验收目标','']
 for level in plan['goal_levels']:
  lines += ['**'+level['id']+' '+level['title']+'**','']+['- '+s for s in level['exit_gates']]+['']
 lines += [plan['shortest_dependency_path'],'','## 当前科学覆盖','',
  '| 路径 | 已核实覆盖 | 剩余 |','|---|---|---|',
  '| teacher1337 | {sequences}/{total}完整，{events}事件、{labels}标签、{factors}因子行 | {remaining}序列 |'.format(**qualified1337),
  '| teacher3407 | 五项'+str(teacher_snapshot['five_scope_sequences'])+'/'+str(teacher_snapshot['total_sequences'])+'、'+str(teacher_snapshot['five_scope_events'])+'事件；完整六项'+str(teacher_snapshot['complete_six_scope_sequences'])+'/'+str(teacher_snapshot['total_sequences'])+' | 原五项尚余'+str(teacher_snapshot['total_sequences']-teacher_snapshot['five_scope_sequences'])+'序列；完整目标/轨迹、因子及混合来源消费准入 |',
  '| 主森林2027 | 6/46完整 | 40序列，已授权一次A100完整验收 |',
  '| V2V | 5/81单元 | 76单元，容量与姿态协议阻碍 |',
  '| 来源读取 | '+str(source_batches['complete_SHA_groups'])+'/'+str(source_batches['total_groups'])+'组完整SHA | 当前'+source_text+'；未用rank '+','.join(map(str,source_batches.get('unused_ranks',[])))+' |','',
  '五项覆盖沿用其记录时间；本轮新增完整六项teacher序列'+str(plan['current_bounded_step'].get('new_qualified_sequences',0))+'。准备、来源校验、启动和CPU增长均不等于科学验收。','',
  '## 本次运行与历史中断','']
 for ident,title in (('teacher3407_optimized_replacement','3090 teacher'),
                     ('teacher3407_five_scope_supplement','本机0056'),
                     ('source_remaining23','来源读取')):
  item=current_by_id.get(ident)
  if item:
   lines += ['- '+title+'：'+item['state']+'。'+item['next']]
 lines += ['- 历史0056首次尝试缺终态，历史rank7远端exit=1；原失败及原因未知记录保留。它们不代表以上当前尝试状态，新尝试也不证明旧故障原因已解决。']
 if source_current.get('evidence'):
  lines += ['- 当前来源观察：[原始带时间戳记录]('+source_current['evidence']['path']+')；完整归档和选定文件SHA未收口前不供数值使用。']
 for key,title in (('teacher3407_0056_interruption_resolution','0056中断查因'),
                   ('teacher1337_rank7_cause_review','rank7来源中断查因'),
                   ('teacher3090_current_internal_progress','3090最新真实计数'),
                   ('teacher3407_optimized_linux_dispatch','新优化版Linux准入'),
                   ('priority_actual_source_aware_consumer','混合来源实际训练入口')):
  if key in runtime:
   item=runtime[key]
   lines += ['- '+title+'：[带时间戳核验记录]('+item['evidence']['path']+')；不计作新增完整teacher序列。']
 launch=runtime.get('teacher3407_0087_report_control')
 if launch:
  latest=launch.get('latest_production') or {}
  lines += ['- 0087本地报告修正版：'+launch['state']+'；本次开始'+str(launch.get('started_at',launch.get('at')))+'；观察'+str(launch.get('observed_at',launch.get('at')))+'；墙钟'+str(launch.get('elapsed_wall_seconds','未知'))+'秒。最新'+str(latest.get('labels','未知'))+'/17307标签，CPU累计'+str(latest.get('CPU_seconds','未知'))+'秒（生产时间'+str(latest.get('at','未知'))+'）；独立读回完成='+str(launch.get('independent_readback_complete',False))+'。']
 teacher=runtime.get('teacher3090_current_internal_progress',{}).get('observation',{})
 lines += ['', '3090当前生产计数及CPU（各记录时间可能不同，陈旧值不计新进展）：','']
 if teacher:
  lines += ['任务'+teacher['task_id']+'；观察'+teacher['at']+'；平台状态'+teacher['status']+'；绑定'+str(teacher.get('last_worker','未知'))+'。']
  for name,value in sorted(teacher.get('sequences',{}).items()):
   phases_now=value.get('latest_internal_by_phase',{})
   progress=phases_now.get('production/frozen_target_progress',{}).get('progress',{})
   counts=progress.get('label_counts',{})
   samples=value.get('last_CPU_samples',[])
   sample=samples[-1] if samples else {}
   delta=value.get('comparable_CPU_delta',{})
   lines += ['- '+name+'：'+str(progress.get('current_phase','阶段未知'))+'，numeric完成'+str(counts.get('numeric',{}).get('completed','未知'))+'标签，trajectory完成'+str(counts.get('trajectory',{}).get('completed','未知'))+'标签；CPU采样墙钟'+str(sample.get('wall_seconds','未知'))+'秒、累计'+str(sample.get('CPU_seconds','未知'))+'秒，增量'+str(delta.get('CPU_seconds','未知'))+'/'+str(delta.get('wall_seconds','未知'))+'墙钟秒。内部计数对应计算墙钟'+str(progress.get('wall_seconds','未知'))+'秒，采样与生产记录不混作同一时刻。']
 else:
  lines += ['本轮没有当前任务的内部生产观测；不沿用前任务计数。']
 production=plan.get('production_observation',{})
 if production:
  lines += ['','生产计数证据：'+json.dumps(production,ensure_ascii=False) if len(json.dumps(production))<1000 else '生产计数详细记录保留于机器可读计划，未获得完整序列样本前不推算ETA。']
 lines += ['','## 当前队列','', '| 类别 | 项目 | 实际状态 | 下一步 |','|---|---|---|---|']
 for item in plan['operating_queue']:
  lines += ['| '+item['category']+' | '+item['id']+' | '+item['state']+' | '+item['next'].replace('|','／')+' |']
 lines += ['','当前待批仅：'+', '.join(plan['current_pending_authorization_ids'])+'。3090优化后重跑及0087本地对照已有直接授权，不重复询问。','',
  '历史成功控制和失败尝试另存execution_history，不作为活任务；不能因失败记录被保留就自动重试。','', '## 六个交付阶段','']
 for stage in phases:
  lines += ['**'+stage['id']+' '+stage['name']+'**','']+['- '+a for a in stage['actions']]+['','验收：'+'；'.join(stage['exit'])+'。','']
 lines += ['## 原A–K完整范围','']
 for row in rows:
  lines += ['**'+row['package']+' '+row['name']+'**','', '验收：'+'；'.join(row['exit_gates'])+'。','']
 lines += ['## 运行规则','']+['- '+r for r in plan['management_rules']]+['',
  '总ETA未知。两数据集完整公平主表、恢复的独立价值、真实因果案例、独立全指标/统计和成本证据同时闭合才达到论文证据齐备；实验完成并不保证优势或发表。','',
  '[完整机器可读计划]('+str(P/'publication-readiness-plan.json')+') · [原始目标]('+plan['goal_source']['path']+') · [正式实验合同]('+plan['formal_contract']['path']+')','']
 return '\n'.join(lines)

ap=argparse.ArgumentParser()
ap.add_argument('--step-record',type=Path,help='Current bounded action record; historical evidence alone is not new progress')
args=ap.parse_args()
current_step={'classification':'reconciliation_only','reason':'Existing evidence references reconciled; no new execution inferred.',
              'new_numeric_acceptance':False,'new_numeric_run_started':False,'new_source_transfer_started':False,
              'new_qualified_sequences':0,'goal_complete':False}
current_step_ref=None
if args.step_record:
 current_step=json.loads(args.step_record.read_bytes())
 assert current_step['kind']=='bounded_goal_step_evidence_v1'
 assert not current_step['goal_complete']
 for value in current_step.get('new_evidence',[])+current_step.get('current_live_evidence',[]):
  assert ref(value['path'])==value
 current_step_ref=ref(args.step_record)
audit=json.loads((P/'verified-evidence-and-scoped-coverage.json').read_text())
live_path=sorted(P.glob('live-*.json'))[-1]
live=json.loads(live_path.read_text())
a100_workers=[w for w in live.get('workers',[]) if w['id'].startswith('10.100.34.18-A100:gpu')]
a100_occupied=set()
for worker in a100_workers:
 if worker.get('task'):
  a100_occupied.update(int(i) for i in worker['id'].split(':gpu')[1].split(','))
a100_summary='截至'+live['at']+'，'+('；'.join(
 'GPU'+w['id'].split(':gpu')[1]+('绑定'+w['task']['id'] if w.get('task') else 'worker无任务')
 for w in a100_workers) if a100_workers else 'A100 worker列表不可核实')
a100_summary+='。按全部4卡/8卡物理交集保留占用；空worker只代表候选，实际环境准入仍须重新通过'
live0010=dict(live['112_0010'])
continuation_path=P/'current-terminal-source-continuation.json'
continuation=json.loads(continuation_path.read_bytes()) if continuation_path.exists() else None
terminal0010=source_transfer=None
if continuation:
 for key in ('terminal_0010','source_rank5','cache_decision'):
  assert ref(continuation[key]['path'])==continuation[key],key
 for value in continuation.get('completed_source_batches',[]):
  assert ref(value['path'])==value
 source_ref=continuation.get('current_source_transfer',continuation['source_rank5'])
 assert ref(source_ref['path'])==source_ref
 terminal0010=json.loads(Path(continuation['terminal_0010']['path']).read_bytes())
 source_transfer=json.loads(Path(source_ref['path']).read_bytes())
 assert terminal0010['container_ID']==live0010['container_ID']
 live0010.update(state=terminal0010['state'],wall_seconds=terminal0010['wall_seconds'],
                 latest_progress=terminal0010['latest_production'],CPU_seconds=None,
                 CPU_delta_seconds=None,CPU_delta_wall_seconds=None,
                 last_observed_CPU_seconds=terminal0010['last_observed_CPU_seconds'],
                 terminal_evidence=continuation['terminal_0010'])
running0010=live0010['state']['Running']
state0010='failed_timeout_evidence_preserved' if terminal0010 else ('running' if running0010 else 'terminal_readback_pending')
next0010=('原4小时到期退出；28份小文件完整SHA读回，1.04GB工作数据库保留112且已远端完整SHA；末次轨迹100/124，尚不合格。先准备并验证有效修复，新重跑须单独批准' if terminal0010 else
          '原4小时上限内保持；终态后collect_retry0010_once.py到新外置目录；不得重试' if running0010 else
          '容器已终态；先完整保存本次证据、识别成败并执行原收集器，失败不自动重试，合格索引仍须完整报告')
eta0010=('0010本次最终墙钟14400.393秒，因原上限失败；下一次未授权，完成ETA未知。原始来源读取与数值计算分开记录，来源批次ETA未知' if terminal0010 else
         '未知；0010原尝试截止约11:33，北京时间，不是成功ETA' if running0010 else
         '0010已终态，收集及结果判定待完整读回；其他路径ETA未知')
source_next=(source_transfer['next'] if source_transfer else
             '原入口拒绝除0060外活容器；0010退出并资源重验后advance_one_batch.py --advance；一次只一个rank，失败不前进')
source_state_text=('rank'+str(source_transfer['rank'])+'来源传输中；完整SHA已收口'+str(len(continuation.get('completed_source_batches',[])))+'/5组' if source_transfer else '来源后续等待资源准入')
source_authority=('current rank'+str(source_transfer['rank'])+' source-only once consumed; unconsumed ranks='+','.join(map(str,source_transfer['remaining_unconsumed_ranks'])) if source_transfer else 'five ranks source-only once each unconsumed')
packages=[
 ('A','现有回放和独立验收收口','partly_qualified',
  'Top1/K4 六组合276序列、主森林1337/3407既有语义证据、recovery-off2027完整46序列证据复用。主森林2027仅6/46完整合格，尚余40。',
  ['主森林2027在物理不重叠A100四卡执行已批准完整重跑；保留6序列结果。','完成其46序列、7445事件、225177因子行、五项独立语义检查及全部注册产物SHA。','补其他recovery-off种子/路径；每次先识别已有合格报告、失败和剩余一次授权，禁止重复消耗。'],
  ['每种子/配置完整来源、因子、状态、动作、输出覆盖','所有产物完整SHA与独立数值报告，而非平台completed'],[], 'A100 / 原活验收保持'),
 ('B','正式9D运动与协方差','qualified_components_applicability_remaining',
  '六数据组合已有raw-seven、world-state和full9D协方差独立数值证据，复用合格拟合。',
  ['为每个正式回放路径绑定当前输入、因果速度、首观测/未匹配模型与完整9×9协方差。','核对空帧、未知速度、yaw残差、跨项和正定性，补未覆盖运行时契约。'],
  ['train-only选择与完整test缓存身份','所有方法消费相同适用输入且没有未来信息'],[], 'Mac外置盘只读桥接 / 合格执行环境'),
 ('C','最终身份模型资格','qualified_components_applicability_remaining',
  'SPD三种子677744行；V2V三种子2364754行独立checkpoint证据及当前来源桥接复用。',
  ['对正式G/H每条输入、特征、时序监督和跨端路径核对已验模型适用性。','仅对确实不适用的输入/协议训练独立冻结模型，不重复已验训练。'],
  ['每数据集各1337/2027/3407模型来源和逐行前向','checkpoint选择仅train开发分组，不择优报告种子'],['B'], '合格多卡资源；已有模型优先复用'),
 ('D','完整teacher与学习式优先级','running_and_dependency_blocked',
  'teacher1337六项检查及因子合格10/46，1055事件/832675标签/29333因子；3407仅目标/轨迹/因子这一范围合格1/46，尚未证明完整六项teacher准入。1337完整因子总数229212，3407为223355，不能套用2027。',
  [next0010,source_next,'3090保持3407四路验收，45序列完成后与0087汇合；仅准入和CPU增长不算目标合格。','补1337余36序列独立验收；主森林2027完整通过后构造并验收适用2027 teacher。','分别完成每数据集/种子/受限历史支持的teacher、train内holdout优先级选择、NumPy排序/轨迹/参数核验及完整learned回放。'],
  ['所有适用训练序列、教师目标和因子完整','各种子独立优先级checkpoint与因果运行时接入','teacher模型目标不宣称真实身份风险'],['A','B','C'], '112 / 3090整机 / 准入后A100'),
 ('E','M0–M4机制诊断','partial_evidence_with_strict_failure',
  '13配置指标及部分条件干预证据复用。M3-2027旧controlled入口预测3299/3316行不一致；后来单线程BLAS候选尚未执行，不能混用两次入口SHA或授权。112原11份源码本轮全部匹配；指标相同不能替代严格复现。M4−M0三种子平均HOTA/IDF1/AMOTA为负，保留。',
  ['M3候选及完整收集器已准备：保留原21序列3316帧逐字节标准，待一次专项授权、0010终态及新鲜资源/输入准入；不修改工作树。','查清原运行时/BLAS来源，局部单线程对照不能证明历史根因或完整复现。','保留57见证的19离散birth变化、21超阈score-only、17阈内score-only区分。','补错误融合到birth/kill/身份持续损坏的因果证据，不能把几何关联或无关联当作恢复收益或FP证明。'],
  ['M0/M2/M3/M4各3种子、M1一个确定性结果','原关联/预测复现标准及所有21序列3316帧覆盖','原容差下完整独立指标与可追溯因果链'],[], 'Mac外置盘证据分析 / 合格CPU环境'),
 ('F','精确模型与恢复机制','qualified_synthetic_components_remaining_physical_scope',
  '192有限精确案例、18因果合成运行（15真实当前输出恢复见证）、12rolling expiry/36事务复用。42物理代理流零输出恢复，不等于实际遮挡证明。',
  ['补所有合同事件类型、前提违例、合法身份历史/动作和组件乘积证据。','检查Z、遗漏质量、前沿界、η、κ、同动作集regret及非平凡界。','补真实交叉/遮挡原因、过去仅前沿覆盖分支的恢复、当前合法决策变化；保留负例。'],
  ['有来源可追溯的有效恢复而非重排序','完整理论前提、反例和真实输入/模型适用性','独立精确参照和原专项容差'],['B','C'], 'CPU只读分析 / 准入后精确事件执行'),
 ('G','两个数据集真实机制主表','incomplete',
  'V2V当前5/81单元合格；首种子delay0的5序列783帧/217879预测已绑定。SPD val为已见探索性，不是未见确认性。',
  ['修复V2V单元5容量路径，保持预算；先捕获精确失败计数与组件，禁止仅按digest去重或跳失败事件。','完成3种子×3条件×9序列全部81单元，不将783帧当1993帧全test。','处理原姿态来源与刚体门槛不一致：1993帧原逆矩阵已精确复现，但354帧仍不通过原门槛；不能改矩阵/容差后偷换原协议。','完成SPD和V2V全部合同方法：强单端、几何融合、learned+CI、JPDA、PKF、MHT、Top-K、不可恢复图、确定性与完整学习式方法。'],
  ['同检测/embedding/运动/源输入预算','所有学习方法3种子、完整序列、独立预测与指标','V2V train/test重叠披露；额外物理session映射不新增为门槛'],['B','C','D','E','F'], 'ubuntu26-2留给V2V；其他已准入资源按物理互斥'),
 ('H','恢复、历史与计算分配消融','partly_qualified',
  'recovery-off2027 supplied train完整46序列已验；不等于完整消融或unrestricted regret。',
  ['完成其他种子恢复关闭的bound/teacher/learned路径。','受限历史重新构造适用teacher/priority，禁止移植unrestricted模型。','补无历史、固定展开、上界展开和学习式展开，分离恢复、特征、候选生成和更多计算的影响。'],
  ['每支持域独立输入/排序/状态/成本核验','恢复有可区分贡献，不被M3修复或更强特征解释'],['D','F'], 'train内开发；正式配置冻结后回放'),
 ('I','同资源与成本曲线','formal_measurement_pending',
  '已有组件耗时不是正式隔离重复测量。DMSTrack正式资源配对仍0，旧warmup失败保留。',
  ['train内选并冻结：宽度1/4/16/64、展开64/256/1024、动作1024/4096，仅执行各方法真实支持组合。','补MHT Linux完整合同及既有授权门槛；不把相同K视为同资源。','在相同硬件/线程/批大小隔离负载中，预热单列，每配置至少3次资源重复。','包含源因子/前沿/状态/cache/模型/重算的总内存与CPU/GPU成本，输出吞吐及p50/p95/p99/max延迟。'],
  ['资源选择不看test','完整配置、实际资源、3重复、warmup和成本归因','无并行验收污染正式资源比较'],['D','G','H'], '独占准入环境，不与当前teacher共享测量'),
 ('J','公开方法原生复现','partly_qualified_with_external_asset_block',
  'CoopTrack/DMSTrack已有原生执行、预测与指标九类协议字段证据复用。SparseCoop本轮64batch384sample Linux无损传输对照已合格，非八卡/训练验收。',
  ['SparseCoop把已验无损image传输接入原8rank、每rank batch6、24worker、prefetch2入口；不改采样/RNG/FP16/预算。','先完成192worker与原模型实际内存准入及八卡一步资格，后续800epoch原训练、checkpoint/query链、协同训练和原生评价分别验收。','保持SparseCoop label-cleaned 2Hz单列。','获取Long-SCOPE作者可核验实现、权重或充分算法资产，绑定版本再原生复现；没有资产明确未完成，不填文献数字。'],
  ['作者版本/实际权重/原生特征/split/类/频率/ROI/runtime/预测指标全部绑定','原生与统一输入适配表分列','不能把一步资格或CPU边界对照写成完整训练'],[], 'ubuntu26-2按V2V优先级串行使用；不抢占teacher'),
 ('K','独立指标、统计和论文交付','incomplete',
  '第一阶段13配置指标和既有配对bootstrap组件复用；不是整篇论文结果。',
  ['汇合各方法全部种子/序列，完整独立HOTA/AssA/DetA/IDF1/AMOTA/AMOTP/FP/FN/IDS/Frag。','保留V2V原生AMOTP单位、方向和40 recall分母；均值/样本标准差、固定1337和10000次序列cluster配对bootstrap。','生成机制表、真实两数据集主表、原生公开方法表、消融、成本曲线、校准/界和真实恢复失败案例。','逐结论绑定源码/配置/Task ID/输入与产物SHA/独立验收，保留负结果与失败尝试。','结果不支持恢复独立优势时调整论文主张，不能用实验跑完冒充研究结论成立。'],
  ['全部核心表无缺种子/序列、无占位指标','若保留原恢复优势主张，两数据集完整方法均须在合格协议下优于强单端和同资源多假设基线；否则原论文完成门槛仍未满足','全部恢复主张有因果见证且无未来信息/历史回写','两数据集对强单端、同势Top-K、同资源MHT完整比较','不以明显FP/FN或总体质量下降换局部身份改善'],['A','B','C','D','E','F','G','H','I','J'], 'Mac外置盘证据汇总、独立评价与论文表图')]
rows=[dict(package=x[0],name=x[1],status=x[2],verified_scope=x[3],remaining_actions=x[4],exit_gates=x[5],depends_on=x[6],resource=x[7],complete=False) for x in packages]
phases=[
 {'id':'R0','name':'来源、进度和授权总账','actions':['61份关键证据完整SHA复核完成','保留所有活任务；明确可复用覆盖与原失败','准备下一入口，只在原授权和物理/输入准入满足时执行'],'exit':['所有待执行单元有来源、一次授权状态和收集器'],'eta':'本轮已完成总账与计划；入口准备继续'},
 {'id':'R1','name':'完整训练回放与teacher收口','actions':[next0010,source_next,'保持3407现任务，逐序列完整验收；补1337剩余','A100释放后2027完整验收，再构造2027适用teacher'],'exit':['所有所需种子teacher完整覆盖、来源SHA、目标和因子独立通过'],'eta':eta0010},
 {'id':'R2','name':'机制与公开路径阻碍并行解决','actions':['M3严格复现和真实恢复因果链','V2V容量与原姿态门槛问题','SparseCoop原八卡资源/一步资格；Long-SCOPE作者资产'],'exit':['对应阻碍通过原标准；没有资产不勾选完成'],'eta':'未知；资产和新失败诊断不作虚构日期承诺'},
 {'id':'R3','name':'学习式配置和资源冻结','actions':['每支持域自己的priority train holdout选择与完整NumPy排序','train-only资源选择；冻结所有正式配置/预算/模型'],'exit':['三种子优先级与合法动作、状态、成本接入独立通过'],'eta':'待R1与适用B/C完成后实测'},
 {'id':'R4','name':'正式主表与消融全集','actions':['G/H全部方法、数据集、种子和条件完整回放','产物逐字节读回并独立评价；不重复已合格单元'],'exit':['完整预测、全部指标、逐序列与三种子结果'],'eta':'待每类首个完整合格单元后以分组成本估计'},
 {'id':'R5','name':'隔离成本、统计与投稿证据','actions':['每配置至少3次隔离成本测量，预热单列','配对bootstrap、表图、真实案例和失败披露','结论与全部证据可追溯审计，生成可复现实验包'],'exit':['原A–K完成门槛全部满足；无局部完成替代','论文主张由实际正负结果支持'],'eta':'未知；不将单schedule ETA外推为整篇论文日期'}]
queue=[
 {'id':'keep_0010','state':state0010,'task':live0010['container_ID'],'route':'SSH112 existing container','authority':'current once retry consumed; collection allowed','next':next0010,'collector':str(ROOT/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/sequence0010-current-raw-retry-input-preparation/complete-candidate/collect_retry0010_once.py')},
 {'id':'keep_teacher3407','state':'running','task':'8c007e2ab4a84fc0985ddbf0cfedf94b','route':'3090 whole host four CPU lanes CUDA disabled','authority':'replacement authorized and consumed','next':'只读检查真正内部进度，终态完整注册产物SHA及目标/因子覆盖；不停止重启'},
 {'id':'source_remaining23','state':source_transfer['state'] if source_transfer else 'waiting_existing_112_job','route':'112 stream to Mac external','authority':source_authority,'next':source_next,'entry':str(ROOT/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/remaining23-batch-source-preparation-20261028T1916/advance_one_batch.py')},
 {'id':'mainforest2027','state':'waiting_physical_A100' if not a100_workers or all(a100_occupied.intersection(g) for g in ((0,1,2,3),(4,5,6,7))) else 'candidate_group_requires_fresh_full_admission','route':'A100 either four via ClearML only','authority':'split-storage full retry once unused','next':a100_summary+'；不入队抢占','entry':str(BASE/'forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026/dispatch_split_either_four_once_20261029.py')},
 {'id':'SparseCoop_native_integration','state':'prepared_waiting_specific_package_publication','route':'ubuntu26-2 after fresh physical and memory admission','authority':'original eight-rank once remains unused; new publication retains separate gate','next':'81,920字节7成员候选及入口/收集器就绪，44项本地控制通过；调度器旧包大小残留已在执行前修正，包内容未变。先取得新包具体发布授权并完整SHA读回，再沿用原一次资格授权与新鲜资源准入。64batch控制不证明192worker/模型内存峰值'},
 {'id':'V2V_unit5','state':'single_failed_transaction_prepared_waiting_specific_authorization','route':'ubuntu26-2 one empty four-card worker after whole-host overlap and original runtime admission','authority':'last retry consumed; exact new package publication and one diagnostic await explicit approval','next':'2,500,054字节7成员源包95a72512...完整读回，151源码、7985输入成员和1.22GB数据库绑定；29项单事务入口控制及18项观察器检查通过。只在新副本调用原第272号事务一次，原GPU准入流程保持，记录回滚前容量，所有注册产物完整读回。不能把冷缓存恢复诊断当完整序列修复；不改预算或去除计费历史'},
 {'id':'V2V_pose','state':'strict_gate_unresolved','route':'Mac external locked original environment','authority':'prior diagnostics consumed','next':'原1993帧精确来源已有；对354刚体门槛失败建立来源/几何解释，再走具体新检查授权'},
 {'id':'M3_2027','state':'separate_single_BLAS_candidate_prepared_waiting_specific_retry_grant','route':'SSH112 after0010terminal and fresh original input/runtime/resource gates','authority':'old controlled replay once grant consumed; separate single-BLAS candidate grant pending','next':'旧19份终态产物再次完整SHA读回；112原11份源码全部匹配。4份18,924字节小文件及完整收集器、10项收集控制准备完毕；保留原21序列3316帧预测/关联/诊断逐字节标准，等待具体一次授权，不把局部CI对照当历史根因证明'},
 {'id':'priority_linux','state':'dependency_and_publication_gate','route':'qualified Linux after full teacher','authority':'separate Linux package gate remains','next':'完整目标合格后绑定mixed11+35来源/序列holdout/出口/收集器，具体包就绪后处理授权'},
 {'id':'MHT_and_DMSTrack_cost','state':'contract_or_retry_gate','route':'isolated same-resource environment','authority':'existing MHT contract decision and DMSTrack failed-warmup retry gate retained','next':'具体测量合同和候选完备后进入批准范围；已有原生指标复用'},
 {'id':'Long_SCOPE','state':'external_asset_missing','route':'primary author assets only','authority':'read-only asset research permitted','next':'获取可核验作者源码/权重或足够复现资产；未获得不声称完成'}]
plan={'version':'2026-10-29-full-contract-replan-v1','at':datetime.datetime.now().astimezone().isoformat(),'objective':'Complete full original Recover Before Fuse A–K publication evidence without weakening scope or scientific gates','goal_complete':False,'publication_evidence_ready':False,'native_integration_candidate':ref(ROOT/'docs/recover-before-fuse/SparseCoop-lossless-loader-candidate-20261029/native-eight-rank-integration/candidate-readiness.json'),'goal_source':ref('/Users/lbin/.codex/attachments/fe7b3ffd-6692-4c11-8198-014dbd00c8f7/goal-objective.md'),'formal_contract':ref('/Users/lbin/thesis/tracking/recover-before-fuse/experiments.md'),'current_evidence_audit':ref(P/'verified-evidence-and-scoped-coverage.json'),'live_evidence':ref(live_path),'source_transfer_admission':ref(P/'source-transfer-resource-observation-20261029T0930.json'),'scientific_invariants':{'seeds':[1337,2027,3407],'semantic_atol':1e-8,'semantic_rtol':1e-8,'factor_tolerance':1e-4,'special_stricter_criteria_preserved':True,'M3_prediction_byte_gate_preserved':True,'no_test_selection':True,'no_future_or_history_rewrite':True,'no_auto_commit_push':True,'live_jobs_and_failures_preserved':True,'all_new_storage':str(BASE),'reduced_scope_is_not_goal_completion':True},'coverage':audit['coverage'],'packages':rows,'milestones':phases,'execution_queue':queue,'overall_completion_percentage':None,'overall_ETA':None,'ETA_reason':'Heterogeneous units, unknown per-path costs and unresolved scientific/runtime/assets gates; no credible aggregate percent or deadline. Report attempt wall time separate from CPU cumulative and I/O.','deliverables':[{'name':'机制诊断13配置表和因果链','packages':['E','K']},{'name':'精确后验、事件/反例、合法恢复与界','packages':['F','K']},{'name':'SPD已见val与V2V官方test完整机制主表','packages':['A','B','C','D','G','K']},{'name':'恢复/历史/分配消融表','packages':['H','K']},{'name':'隔离同资源精度/内存/延迟曲线','packages':['I','K']},{'name':'独立原生协议公开方法表','packages':['J','K']},{'name':'全种子统计、真实正负案例、失败披露','packages':['E','F','G','H','K']},{'name':'源码配置模型输入产物SHA及命令的复现清单','packages':list('ABCDEFGHIJK')}], 'decision_rules':['Execution success and platform completed never imply scientific acceptance.','Each cohort has its own source-derived row totals; do not reuse225177for1337or3407teacher.','Keep failing/negative outcomes; if independent recovery value is unsupported, revise paper claim instead of selection or tolerance changes.','No new failure retries or specific protected publication without applicable authority.','No task is complete unless all original-scope exit gates are supported; external asset absence remains explicit.']}
assert [r['package'] for r in rows]==list('ABCDEFGHIJK')
observer=ROOT/'docs/recover-before-fuse/V2V-state-before-filter-optimization-20261027/unit5-qualified-overlay-preparation/four-card-route/failed-transaction-observer-20261029/candidate-readiness.json'
asset=P/'Long-SCOPE-primary-asset-observation-20261029.json'
single_event=observer.parent/'single-event-release-readiness.json'
m3_audit=P/'M3-attempt-identity-audit/attempt-identity-and-source-readback.json'
m3_contract=P/'M3-attempt-identity-audit/single-BLAS-reviewed-execution-contract.json'
plan['continuation_preparation']={'V2V_capacity_observer':ref(observer),'V2V_single_failed_transaction':ref(single_event),'Long_SCOPE_primary_asset_recheck':ref(asset),'M3_attempt_identity':ref(m3_audit),'M3_single_BLAS_execution_contract':ref(m3_contract),'new_numeric_acceptance':False,'new_experiment_launched':False}
plan['current_bounded_step']=current_step
plan['current_bounded_step_record']=current_step_ref
plan['runtime_summary']={'0010':live0010,'teacher3407':live['tasks']['teacher3407'],
                         'platform_observation_at':live['at'],'source_transfer':source_transfer}
production_observation=None
if current_step.get('teacher3407_production_observation'):
 value=current_step['teacher3407_production_observation']
 assert ref(value['path'])==value
 production_observation=json.loads(Path(value['path']).read_bytes())
 assert production_observation['platform_observation']==ref(live_path)
 assert production_observation['task_id']==live['tasks']['teacher3407']['id']
 plan['runtime_summary']['teacher3407_production_observation']=dict(record=value,**production_observation)
prefix_control_pointer=P/'prefix-json-cache-candidate/latest-control-observation.json'
prefix_control=None
if prefix_control_pointer.exists():
 prefix_control_ref=json.loads(prefix_control_pointer.read_bytes())
 assert ref(prefix_control_ref['path'])==prefix_control_ref
 prefix_control=json.loads(Path(prefix_control_ref['path']).read_bytes())
 plan['continuation_preparation']['prefix_JSON_control']=prefix_control_ref
 plan['continuation_preparation']['historical_local_candidate_control_present']=True
 plan['runtime_summary']['prefix_JSON_control']=prefix_control
 queue.append({'id':'prefix_JSON_control','state':prefix_control['state'],'task':str(prefix_control['PID']),
               'route':'Mac external qualified0078; original labels reused',
               'authority':'first optimization qualification within current direct publication goal; failed0010 retry not authorized',
               'next':('完整0078对照及独立读回已完成，无需重复；逐树一次解析候选也已完成，0010修正版等待新的专项授权。历史计时不作正式资源比较。' if prefix_control['independent_readback'] else '完整核对40事件26352原标签摘要及原冻结结果，终态完整SHA；本机旧基线计时不同时，不作正式资源比较。通过后才能准备112环境与0010新尝试，原4小时和另行重跑授权保留')})
jumps_control_pointer=P/'prefix-jumps-once-candidate/latest-control-observation.json'
jumps_control=None
if jumps_control_pointer.exists():
 jumps_control_ref=json.loads(jumps_control_pointer.read_bytes())
 assert ref(jumps_control_ref['path'])==jumps_control_ref
 jumps_control=json.loads(Path(jumps_control_ref['path']).read_bytes())
 plan['continuation_preparation']['per_tree_jumps_control']=jumps_control_ref
 plan['runtime_summary']['per_tree_jumps_control']=jumps_control
 queue.append({'id':'per_tree_jumps_control','state':jumps_control['state'],'task':str(jumps_control['PID']),
               'route':'Mac external qualified0078; original label bytes reused',
               'authority':'first structural parser optimization control under current direct goal; no new0010 retry',
               'next':('完整0078逐标签、整报告及独立读回已完成，无需重复；0010的20文件新入口已准备，等待专项授权和原Linux准入。0078结果和耗时不外推为0010已修复。' if jumps_control['independent_readback'] else '完整0078逐标签和整报告对照及独立读回；保留全部树断言/数值表达式，结果和耗时不外推为0010已修复。')})
retry0010_readiness=P/'prefix-jumps-once-candidate/sequence0010-preparation/reviewed-once-retry-readiness.json'
if retry0010_readiness.exists():
 plan['continuation_preparation']['0010_source_bound_parser_retry']=ref(retry0010_readiness)
 queue.append({'id':'0010_source_bound_parser_retry','state':'prepared_specific_once_approval_pending',
               'route':'112 original Python/image, fresh resource/source/synthetic admission',
               'authority':'new failed-attempt retry and 20 small files186891B staging require the pending specific reply; old grant consumed',
               'next':'新尝试待专项回复；之后20小文件完整读回、原Linux运行时合成与来源准入，才执行124事件六项独立检查和2003因子行。原14400秒、1e-8/1e-4及无新增资源限制保持。',
               'entry':str(retry0010_readiness.parent/'control_retry0010_once.py'),
               'collector':str(retry0010_readiness.parent/'collect_retry0010_once.py')})
fixed_support_dir=ROOT/'docs/recover-before-fuse/F-fixed0002-event3-support-enumeration-20261029'
fixed_support_receipt=fixed_support_dir/'selected-state-and-current-emission-byte-equivalence.json'
fixed_support_refs=[]
if fixed_support_receipt.exists():
 for name,expected in {
  'fixed0002-event3-exact-support-and-claim-scope.json':'d1fc82c3e675be1c760c22821d933f0b94b8010a0fcb01fc856501004b69859a',
  'independent-support-enumeration-readback.json':'8b0b1bfd8ad308d9a8623cf16c3e73d39ee5b6e29d19c01fc0dc5f467d38c03e',
  'selected-state-and-current-emission-byte-equivalence.json':'7e9da4f19977065f4e143fa72046d9dfe41b0690d09376aa363394521c337b6b',
 }.items():
  value=ref(fixed_support_dir/name)
  assert value['sha256']==expected
  fixed_support_refs.append(value)
 plan['continuation_preparation']['F_fixed_case_support']=ref(fixed_support_receipt)
 plan['local_finite_support_evidence']=fixed_support_refs
 f=next(row for row in rows if row['package']=='F')
 f['verified_scope']+=' 已核验固定0002事件3的四节点前驱：两种独立枚举得到10个合法类，recovery-off事件2限制为7类、下一事件边界仅1类；选回历史类变化，但原28个当前输出和选中状态载荷字节相同，不能作为当前输出恢复或质量收益案例。'
 f['evidence_refs']=fixed_support_refs
 queue.append({'id':'F_fixed0002_support','state':'complete_scoped_finite_support_audit',
               'route':'Mac external original immutable databases, CPU read-only',
               'authority':'bounded first evidence analysis under current complete-A-K goal; no replay/model/GT selection',
               'next':'保留该例为历史类恢复见证；补真正当前输出改变及物理正确性的因果证据。四节点精确支持对照不替代35节点合并全枚举，也不证明F或A–K完成。'})
fixed_figure_path=P.parent/'F-fixed0002-negative-case-figure-20261030/figure-complete-source-and-rendered-QA.json'
if fixed_figure_path.exists():
 fixed_figure=json.loads(fixed_figure_path.read_bytes())
 for key in ('source_manifest','actual_PDF_readback','PDF','color_preview','grayscale_paper_width_preview','caption','figure_data','renderer','checker'):
  assert ref(fixed_figure[key]['path'])==fixed_figure[key]
 assert fixed_figure['original_report_SHAs_passed'] and fixed_figure['actual_PDF_matrix_cells_passed']==30
 assert fixed_figure['actual_PDF_root_labels_passed']==10 and fixed_figure['original_counts_and_SHA_labels_match']
 assert fixed_figure['normal_color_pixels_visually_inspected'] and fixed_figure['grayscale_paper_width_pixels_visually_inspected']
 assert not fixed_figure['clipping_overlap_or_missing_marks_observed']
 assert not fixed_figure['new_scientific_recomputation'] and fixed_figure['new_qualified_sequences']==0
 assert not fixed_figure['full_F_accepted'] and not fixed_figure['full_A_K_complete']
 plan['continuation_preparation']['F_fixed_negative_case_figure']=ref(fixed_figure_path)
 f=next(row for row in rows if row['package']=='F')
 f['evidence_refs'].append(ref(fixed_figure_path))
 f['verified_scope']+=' 已有0002负例已整理为来源绑定的矢量论文图；实际PDF30格/10根类标签及彩色、灰度论文宽度预览核验通过。仅展示已有证据，不新增科学验收或真实恢复收益。'
calibration_scope_path=P/'calibration-existing-evidence-scope-20261030/existing-calibration-scope-readback.json'
if calibration_scope_path.exists():
 calibration_scope=json.loads(calibration_scope_path.read_bytes())
 assert len(calibration_scope['historical_fit_receipts'])==3
 for item in calibration_scope['historical_fit_receipts']:
  assert ref(item['receipt_snapshot']['path'])==item['receipt_snapshot']
  assert not item['held_out_diagnostics_proven_by_receipt']
 for item in calibration_scope['separate_helper_source_snapshots']:
  assert ref(item['snapshot']['path'])==item['snapshot']
 assert not calibration_scope['new_numeric_evaluation'] and not calibration_scope['full_K_accepted']
 assert calibration_scope['canonical_OOF_is_not_added_as_a_new_global_mandatory_gate']
 plan['continuation_preparation']['existing_calibration_scope_index']=ref(calibration_scope_path)
 k=next(row for row in rows if row['package']=='K')
 k.setdefault('evidence_refs',[]).append(ref(calibration_scope_path))
 k['verified_scope']+=' 三份历史SPD nested校准拟合/发布回执已按原来源归类；这些回执不证明独立held-out NLL/Brier/ECE或联合后验校准。现有合格模型不因此失效，也不据此重复拟合。'
 k['remaining_actions'].append('按实际匹配输入/模型cohort及概率含义消费已有校准诊断；尚未覆盖的联合身份后验/质量界须单独证明。若选择canonical OOF路径，单独核对其对应fold合同，不能以旧nested拟合或元数据隔离检查替代数值准入。')
calibration_components_pin=json.loads((P/'operating-plan-current.json').read_bytes())['evidence_refs'].get('K_existing_binary_calibration_components_current_source')
if calibration_components_pin:
 assert ref(calibration_components_pin['path'])==calibration_components_pin
 calibration_components=json.loads(Path(calibration_components_pin['path']).read_bytes())
 assert calibration_components['kind']=='existing_completed_binary_calibration_components_current_source_reconciliation_v1'
 for key in ('current_model_registry','previous_fit_only_scope_index','fit_task_metadata_inventory','table','auditor'):
  pin=calibration_components[key];assert ref(pin['path'])==pin
 registry=json.loads(Path(calibration_components['current_model_registry']['path']).read_bytes())
 expected_table=[]
 assert {x['dataset'] for x in calibration_components['datasets']}=={'spd','v2v4real'}
 for component in calibration_components['datasets']:
  for pin in component['checked_existing_files']:
   assert ref(pin['path'])==pin
  for key in ('original_analysis','independent_statistical_audit'):
   pin=component[key];assert ref(pin['path'])==pin
  report=json.loads(Path(component['original_analysis']['path']).read_bytes())
  audit=json.loads(Path(component['independent_statistical_audit']['path']).read_bytes())
  assert report['bootstrap_seed']==audit['bootstrap_seed']==1337
  assert report['bootstrap_repeats']==audit['bootstrap_repeats']==10000
  assert report['bin_count']==10
  assert not any(report[k] or audit[k] for k in ('full_K_qualified','full_paper_qualified'))
  assert len(report['statistics'])==component['metric_scopes']==(12 if component['dataset']=='spd' else 3)
  assert len(component['current_frontend_joins'])==3
  for join in component['current_frontend_joins']:
   model=next(x for x in registry['current_models'] if x['dataset']==component['dataset'] and x['seed']==join['seed'])
   for key in ('calibration','cache_manifest','original_input_admission'):
    pin=join[key];assert ref(pin['path'])==pin
   assert join['calibration']['sha256']==model['frozen_cache_identity']['calibration_sha256']
   for key in ('calibration','cache_manifest'):
    pin=join[key];assert report['input_sha256'][pin['path']]==pin['sha256']
   assert not join['identity_posterior_calibration_proven']
  for scope in report['statistics']:
   mean=scope.get('raw_calibrated_seed_mean',scope.get('seed_mean'))
   std=scope.get('raw_calibrated_seed_sample_std',scope.get('seed_sample_std'))
   assert scope['metric_order']==['brier','nll','ece']
   for j,metric in enumerate(scope['metric_order']):
    expected_table.append(dict(dataset=component['dataset'],side=scope.get('side',scope.get('scope')),class_scope=scope.get('class_scope','vehicle'),metric=metric,raw_seed_mean=mean[0][j],calibrated_seed_mean=mean[1][j],raw_seed_sample_std=std[0][j],calibrated_seed_sample_std=std[1][j],calibrated_minus_raw=scope['calibrated_minus_raw_mean'][j],paired_sequence_cluster_95pct_CI=scope['paired_sequence_cluster_95pct_CI'][j],values_copied_from_original_report=True))
 assert len(expected_table)==45
 assert json.loads(Path(calibration_components['table']['path']).read_bytes())['rows']==expected_table
 assert all(calibration_components[k] for k in ('existing_components_reused_without_recomputation','all_six_current_frontend_calibration_parameters_SHA_match','SPD_seen_val_exploratory_only','V2V_known_train_test_content_overlap','V2V_rigid_pose_native_metric_gate_not_bypassed'))
 assert not any(calibration_components[k] for k in ('new_fit_or_model_or_matching_or_bootstrap_execution','full_identity_posterior_or_true_risk_calibration_proven','full_K_accepted','full_A_K_complete'))
 plan['continuation_preparation']['K_existing_binary_calibration_components_current_source']=calibration_components_pin
 k=next(row for row in rows if row['package']=='K')
 k.setdefault('evidence_refs',[]).append(calibration_components_pin)
 k['existing_binary_calibration_components']=calibration_components_pin
 k['verified_scope']+=' 已完成SPD三种子21序列7189源帧及V2V三种子9序列1993配对帧的候选存在概率诊断与原独立统计审计已完整SHA重绑定；六份当前前端校准参数一致，15侧/类别范围的45项NLL/Brier/ECE均值、样本标准差及10000次配对序列区间直接复用。SPD仅已见val探索性；V2V已知train/test内容重叠，原刚体/原生指标门槛不变。此证据不校准联合身份后验、不证明TV界或真实恢复收益，未重新拟合/匹配/运行bootstrap。'
calibration_manuscript_pin=json.loads((P/'operating-plan-current.json').read_bytes())['evidence_refs'].get('K_existing_calibration_manuscript_complete_readback')
if calibration_manuscript_pin:
 assert ref(calibration_manuscript_pin['path'])==calibration_manuscript_pin
 qa=json.loads(Path(calibration_manuscript_pin['path']).read_bytes())
 assert qa['kind']=='existing_calibration_supplement_source_render_readback_v1' and qa['pages']==11
 for key in ('PDF','source_TeX','component_index','table','source_binding','checker'):
  pin=qa[key];assert ref(pin['path'])==pin
 assert qa['component_index']==calibration_components_pin
 assert all(qa[k] for k in ('first9_pages_text_exactly_original','all45_actual_PDF_rows_and270_numeric_cells_match_original_rounded_values','full_precision_values_preserved','all11_pages_rendered','contact_sheet_visually_inspected','new_pages10_11_full_resolution_visually_inspected','no_clipping_overlap_missing_labels_observed','no_overfull_or_undefined_references','old_main_source_and_PDF_byte_identical','old_supplement_retained','SPD_seen_val_exploratory_only','V2V_known_train_test_overlap','native_rigid_pose_gate_unchanged'))
 assert not any(qa[k] for k in ('new_fit_matching_bootstrap_or_model_execution','full_joint_posterior_calibration_accepted','full_K_accepted','full_A_K_complete'))
 archive_pin=json.loads((P/'operating-plan-current.json').read_bytes())['evidence_refs']['K_calibration_review_archive_complete_readback']
 assert ref(archive_pin['path'])==archive_pin
 archive=json.loads(Path(archive_pin['path']).read_bytes())
 for key in ('archive','manifest','supplement_QA'):
  pin=archive[key];assert ref(pin['path'])==pin
 assert archive['members']==97 and archive['supplement_QA']==calibration_manuscript_pin
 assert archive['all_members_complete_bytes_equal'] and archive['original_scope_checker_passed'] and archive['all30_original_scope_report_SHA_verified']
 assert not archive['externally_published'] and not archive['new_numerical_execution'] and not archive['full_A_K_complete']
 plan['continuation_preparation']['K_existing_calibration_manuscript_complete_readback']=calibration_manuscript_pin
 plan['continuation_preparation']['K_calibration_review_archive_complete_readback']=archive_pin
 k=next(row for row in rows if row['package']=='K')
 k['current_calibration_supplement']=calibration_manuscript_pin
 k.setdefault('evidence_refs',[]).extend([calibration_manuscript_pin,archive_pin])
 k['verified_scope']+=' 新版本11页补充稿保留原9页文本及主文原字节，新增四表完整呈现45行校准诊断；PDF270数值单元逐项回读、全部页面渲染与新增两页视觉检查通过，97成员审稿包完整SHA读回。未执行新的拟合/指标/模型或对外发布，完整论文与K资格仍未通过。'
output_GT_refs=json.loads((P/'operating-plan-current.json').read_bytes())['evidence_refs']
output_GT_pin=output_GT_refs.get('F0080_output_GT_manuscript_complete_readback')
if output_GT_pin:
 import runpy
 output_GT_archive=output_GT_refs['F0080_output_GT_review_archive_complete_readback']
 validator_pin=output_GT_refs['F0080_output_GT_manuscript_validator']
 assert ref(validator_pin['path'])==validator_pin
 manuscript_validation=runpy.run_path(validator_pin['path'])['validate'](output_GT_pin,output_GT_archive)
 plan['continuation_preparation']['F0080_output_GT_manuscript_complete_readback']=output_GT_pin
 plan['continuation_preparation']['F0080_output_GT_review_archive_complete_readback']=output_GT_archive
 plan['continuation_preparation']['F0080_output_GT_manuscript_validator']=validator_pin
 k=next(row for row in rows if row['package']=='K')
 k['current_output_GT_supplement']=output_GT_pin
 k.setdefault('evidence_refs',[]).extend([output_GT_pin,output_GT_archive])
 k['verified_scope']+=' 新版本12页补充稿保留原11页文本及主文原字节，新增0080选中9D与固定GT对照：1条输出均值改变，但在原50米ROI外，两侧ROI内8预测/3GT/1匹配、7未匹配预测及2未匹配GT相同。PDF16数值格、29来源文件、130成员归档完整核对；明确无该案例ROI内几何收益，不外推原生跟踪/身份收益或完整A–K资格。'
teacher_parser_path=P/'teacher3407-jumps-once-full0087-control/current-observation.json'
teacher_parser=None
if teacher_parser_path.exists():
 teacher_parser=json.loads(teacher_parser_path.read_bytes())
 for key in ('failure','source_workload','repair'):
  assert ref(teacher_parser[key]['path'])==teacher_parser[key]
 plan['continuation_preparation']['teacher3407_structure_control']=ref(teacher_parser_path)
 plan['runtime_summary']['teacher3407_local_structure_control']=teacher_parser
 queue.append({'id':'teacher3407_structure_control','state':teacher_parser['state'],
               'route':'Mac external sealed0087 local paired control only',
               'authority':'first local control consumed; specific report-repair retry request pending',
               'next':'原版20事件17307标签通过原数值函数，但附加历史汇总精确断言失败，完整返回报告未保存，差异字段未知。7份文件完整SHA保留。报告修正补丁及13项控制就绪，重跑待专项回复；当前3090任务保持。'})
 d=next(row for row in rows if row['package']=='D')
 d['remaining_actions'].insert(2,'3407先完成结构解析优化的本地完整对照及独立读回，再核对Linux和长序列适用性；已有报告层失败不自动重跑、不直接部署。')
pose_contract=P/'v2v-pose-contract-audit/source-contract-and-diagnostic-join.json'
if pose_contract.exists():
 pose_report=json.loads(pose_contract.read_bytes())
 assert pose_report['numerical_frames_executed']==0 and not pose_report['native_metric_input_admitted']
 plan['continuation_preparation']['V2V_pose_source_contract_audit']=ref(pose_contract)
 g=next(row for row in rows if row['package']=='G')
 g['remaining_actions'].insert(3,'原来源合同1e-5与后来通用逆姿态1e-6门槛不同；保留二者，先审查明确的原始来源表示合同，再验证实际单向作者几何转换。额外往返超差和刚体拒绝不互相替代，不改矩阵或阈值放行。')
 for item in queue:
  if item['id']=='V2V_pose':
   item['evidence']=ref(pose_contract)
   item['next']='已有源码/报告交叉审计：1098帧刚体通过但额外往返角点超差，107帧刚体拒绝而往返角点无超差。冻结源码原输入1e-5、通用逆姿态1e-6、作者float32单次投影均保留。下一步明确原始来源合同与实际单向几何控制；尚未授权替换通用门槛或运行指标。'
all_config_figure=ROOT/'docs/recover-before-fuse/K-stage1-all-config-tracking-figure-20261029/figure-presentation-QA-readback.json'
if all_config_figure.exists():
 figure=json.loads(all_config_figure.read_bytes())
 for key in ('independent_original_report_and_svg_check','caption','rendered_preview'):
  assert ref(figure[key]['path'])==figure[key]
 assert figure['visual_inspection_completed'] and figure['all_130_SVG_positions_checked_against_original_reports']
 assert figure['new_qualified_sequences']==0 and not figure['new_scientific_metrics_or_bootstrap_execution']
 plan['continuation_preparation']['stage1_all13_tracking_figure']=ref(all_config_figure)
 k=next(row for row in rows if row['package']=='K')
 k['verified_scope']+=' 全13配置10指标原始点图已经原报告130标量、实际SVG130点位和渲染预览核验；保留M3历史失败和M4负结果，无新科学执行或合格序列。'
priority_transition=P/'priority-source-aware-transition/candidate-readiness.json'
if priority_transition.exists():
 transition=json.loads(priority_transition.read_bytes())
 for key in ('entry','source_pins','local_source_preflight','synthetic_boundary_controls'):
  assert ref(transition[key]['path'])==transition[key]
 assert transition['complete_mode_not_executed'] and not transition['priority_training_admitted']
 assert transition['new_qualified_sequences']==0 and not transition['numerical_oracle_executed']
 plan['continuation_preparation']['priority_source_aware_transition']=ref(priority_transition)
 d=next(row for row in rows if row['package']=='D')
 d['remaining_actions'].append('完整45份新报告与原0087来源感知汇总后，使用新连接器绑定现有46个groups文件并完整SHA读回；135源码与46序列化收据已预检，15项边界控制通过，未执行完整连接或训练。无需为重复导出消耗额外存储；原Linux/模型/目标及具体授权门槛仍保留。')
 for item in queue:
  if item['id']=='priority_linux':
   item['evidence']=ref(priority_transition)
   item['entry']=transition['entry']['path']
   item['next']='先等待当前45+0087完整来源感知数值汇总；新只读连接器准备复用46个groups共1372565166字节，完整SHA与逐序列标签数绑定后才进入后续原始训练manifest/因果模型适用性/Linux准入。37拟合9holdout、10轮与原容差不变；完整连接和训练未执行，旧8事件导出失败及授权门槛保留。'
priority_groups_readback=P/'priority-source-aware-transition/full46-groups-readback-20261029/report-readback-and-coverage.json'
if priority_groups_readback.exists():
 groups_readback=json.loads(priority_groups_readback.read_bytes())
 for key in ('full_group_scan','binding','progress','entry','result_reader','preflight','frozen_trainer','frozen_policy'):
  assert ref(groups_readback[key]['path'])==groups_readback[key]
 for value in groups_readback['original_serialization_receipts']:
  assert ref(value['path'])==value
 assert groups_readback['sequence_count']==46 and groups_readback['totals']==dict(groups=1004381,labels=5560061,bytes=1372565166)
 assert groups_readback['sequence_coverage_and_counts_match'] and groups_readback['frozen_reader_and_original_source_bindings_match']
 assert groups_readback['source_representation_only'] and not groups_readback['teacher_targets_recomputed']
 assert not groups_readback['priority_training_admitted'] and groups_readback['new_qualified_sequences']==0
 plan['continuation_preparation']['priority_preserved_groups_full_source_format_readback']=ref(priority_groups_readback)
 d=next(row for row in rows if row['package']=='D')
 d['verified_scope']+=' 原46个训练分组文件已通过读取前后完整SHA和冻结训练读取器检查，1004381组/5560061标签/1372565166字节；该项仅证明来源与格式，不增加目标数值合格序列。'
 d['remaining_actions'][-1]='完整45份新报告与原0087来源感知汇总后，将每序列独立验收标签数与已完成来源/格式核验的46个groups严格连接。原37拟合9holdout、10轮及全部模型/因果输入/Linux准入和具体授权门槛保留；尚未执行完整目标汇总、训练或learned回放。无需重复导出，进入训练前仍须核对文件身份。'
 for item in queue:
  if item['id']=='priority_linux':
   item['groups_source_format_evidence']=ref(priority_groups_readback)
   item['next']='46个groups已完成1372565166字节全SHA及原读取器检查；等待45+0087完整数值报告，严格连接逐序列标签数后继续原manifest、因果模型适用性和Linux准入。来源/格式通过不等于teacher合格或训练准入；37拟合9holdout、10轮和原容差不变，旧8事件失败及门槛保留。'
priority_interface=P/'priority-source-aware-transition/consumer-interface-audit-20261029.json'
if priority_interface.exists():
 interface=json.loads(priority_interface.read_bytes())
 for key in ('audit_entry','source_pins','candidate_manifest','frozen_trainer','frozen_gate','frozen_exporter','current_consumer_readiness'):
  assert ref(interface[key]['path'])==interface[key]
 for value in interface['allocation_source_files']:
  assert ref(value['path'])==value
 for key in ('main','byte','byte_index'):
  value=interface['reusable_main_lineage'][key]
  assert ref(value['path'])==value
 assert interface['original_gate_condition_count']==48 and not interface['unchanged_legacy_consumer_directly_compatible']
 assert sorted(len(v['differing_consumer_runtime_files']) for v in interface['actual_producer_findings'])==[2,5]
 assert not interface['frozen_sources_or_gate_modified'] and not interface['priority_training_admitted']
 plan['continuation_preparation']['priority_mixed_source_consumer_interface_audit']=ref(priority_interface)
 d=next(row for row in rows if row['package']=='D')
 d['remaining_actions'].append('旧consumer来源检查实测拒绝两批实际teacher源码：11序列来源有2份文件不同，35序列来源有5份不同。必须完成混合来源compact-storage consumer准入，保留48条原模型/缓存/事件/目标/容差条件和实际双生产来源；不得把合并源码表伪称任一原生产进程执行过的源码。原主森林3407语义与字节/模型/checkpoint链已复核，完整teacher目标仍未合格。')
 for item in queue:
  if item['id']=='priority_linux':
   item['state']='full_teacher_and_mixed_source_consumer_qualification_gate'
   item['consumer_interface_evidence']=ref(priority_interface)
   item['next']='先完成45+0087完整目标数值汇总；旧consumer对实际两批生产源码有2/5文件差异且会拒绝，需来源感知的compact-storage消费准入和完整manifest。保留48条原准入条件、原37/9划分及10轮，不改或伪造来源；之后按原Linux及具体发布/执行授权进入训练。已核验46份groups直接复用，不重复导出。'
remaining_scope_path=P/'priority-source-aware-transition/remaining-original-teacher-scopes-20261029.json'
if remaining_scope_path.exists():
 scope=json.loads(remaining_scope_path.read_bytes())
 for key in ('entry','source_pins','input_manifest','original_freeze','final_freeze','original_driver','final_driver','current_entry','reused0087_report','reused0087_collection'):
  assert ref(scope[key]['path'])==scope[key]
 assert scope['missing_original_scopes']==['runtime_raw_cache203_context','structure','causal','fresh_state','action']
 assert scope['original_full_six_scope_admission_proven'] is False
 assert not scope['numeric_or_model_executed'] and not scope['priority_training_admitted']
 plan['continuation_preparation']['teacher3407_original_five_scope_supplement']=ref(remaining_scope_path)
 plan['coverage']['teacher3407'].update(qualified_scope='target and search trajectory, native stream identities and factors only',
     original_complete_six_scope_admission_proven=False, full_teacher_training_admission=False,
     remaining_original_scopes=scope['missing_original_scopes'], scope_evidence=ref(remaining_scope_path))
 d=next(row for row in rows if row['package']=='D')
 d['remaining_actions'].append('当前3407入口只调用目标与搜索轨迹两个数值oracle，并另验原生流及因子；它没有执行原完整验收的cache203、structure、causal、fresh_state、action五项。已有0087也仅是上述局部范围合格。须为46序列补齐这五项，绑定同一数据库、原3407缓存/checkpoint、语义1e-8及原因子1e-4；已有目标/轨迹报告经来源核验后复用，不重复耗时计算。缺项固定输入清单和15项篡改拒绝控制已准备；完整运行环境、实际数值补验及适用执行门槛仍未完成，不启动补验或训练。')
 d['exit_gates'].append('3407完整目标/轨迹与另外五项原oracle逐数据库汇合；当前45任务或46个groups完好不能替代六项完整teacher准入')
 r1=next(row for row in phases if row['id']=='R1')
 r1['actions'].append('3407目标/轨迹收口后还需补原五项oracle，不能直接跳到优先级训练；保留全部已验结果和原容差。')
 r1['exit'].append('各序列具备原六项完整独立结果及因子；按来源分别绑定，不继承主森林或其他种子结果')
 queue.append({'id':'teacher3407_five_scope_supplement','state':'source_bound_scope_prepared_storage_runtime_not_qualified',
   'route':'qualified CPU environment after source and compact SQL adapter qualification',
   'authority':'preparation only; this record is neither a publication grant nor a numerical execution receipt',
   'next':'按已固定46序列数据库和原五项oracle准备完整兼容入口；核验实际3407缓存/模型，保留原顺序及1e-8。45+0087原轨迹报告来源合格后复用；此项没有执行数值计算，也未更改当前3090任务。',
   'evidence':ref(remaining_scope_path)})
 for item in queue:
  if item['id']=='priority_linux':
   item['state']='original_six_scope_teacher_and_mixed_source_consumer_gate'
   item['next']='先汇合目标/轨迹/因子报告并补齐cache203、structure、causal、fresh_state、action；当前45任务完成本身仍不够。完整六项teacher来源绑定后，再通过混合来源consumer及Linux/具体发布执行门槛。保留原48条件、37/9划分和10轮；已有groups复用，禁止伪造六项覆盖。'
five_compatibility_path=P/'priority-source-aware-transition/five-scope-compatibility-preparation-20261029/compatibility-report.json'
cache_context_path=P/'priority-source-aware-transition/seed3407-original-cache-context-preparation-20261029/constructor-only-binding.json'
if five_compatibility_path.exists() and cache_context_path.exists():
 compatibility=json.loads(five_compatibility_path.read_bytes())
 context=json.loads(cache_context_path.read_bytes())
 assert compatibility['source_scope']==context['source_scope']==ref(remaining_scope_path)
 assert len(compatibility['finite_software_controls']['cases'])==3
 assert len(compatibility['finite_software_controls']['rejected_mutations'])==5
 assert compatibility['actual_archive_SQL_preparation']['all_original_queries_prepared']
 assert sum(len(v['templates']) for v in compatibility['actual_archive_SQL_preparation']['queries'].values())==44
 assert context['seed3407_original_constructor_passed'] and context['all_named_raw_members_and_sizes_present']
 assert not compatibility['real_numeric_supplement_executed'] and not context['real_database_oracles_executed']
 assert not compatibility['full_teacher_admitted'] and not context['full_teacher_admitted']
 plan['continuation_preparation']['teacher3407_five_scope_schema_SQL_compatibility']=ref(five_compatibility_path)
 plan['continuation_preparation']['teacher3407_original_cache_constructor_binding']=ref(cache_context_path)
 d=next(row for row in rows if row['package']=='D')
 d['remaining_actions'].append('五项补验读取准备：三个有限样本在结构/因果/新状态/动作上的原检查结果一致，五项篡改拒绝；真实封存0087的44种原SQL准备通过。结构入口只额外接受shared_probe_witness_v2标识，原冻结文件和数值算子未改。原CacheAdmission构造器已实际通过，绑定3407原模型、46序列7445事件与16338帧；32676个缓存成员约3.18GB的名称和大小存在，尚未在补验运行环境做全字节读回。以上不计数值合格；下一步准备完整运行入口、收集器及实际环境准入。')
 item=next(item for item in queue if item['id']=='teacher3407_five_scope_supplement')
 item.update(state='schema_SQL_and_original_cache_context_prepared_numeric_supplement_not_run',
    route='qualified CPU environment with original seed3407 cache namespace and versioned schema entry',
    next='读取兼容与原缓存构造器已验证；先完成带完整来源、46序列检查顺序及收集器的可执行入口，实际环境全SHA和适用授权通过后补五项。当前45任务及0087合格目标/轨迹经来源绑定复用，不改原报告或当前任务。',
    schema_compatibility=ref(five_compatibility_path), cache_context=ref(cache_context_path))
five_scope_progress=None
five_scope_pointer=P/'priority-source-aware-transition/latest-five-scope-progress.json'
if five_scope_pointer.exists():
 five_scope_ref=json.loads(five_scope_pointer.read_bytes())
 assert ref(five_scope_ref['path'])==five_scope_ref
 five_scope_progress=json.loads(Path(five_scope_ref['path']).read_bytes())
 assert five_scope_progress['read_only_snapshot'] and not five_scope_progress['full46_teacher_admitted']
 assert not five_scope_progress['priority_training_admitted']
 done=five_scope_progress['completed']
 assert len(done)==len({r['sequence_id'] for r in done})==five_scope_progress['completed_five_scope_sequences']
 for item in done:
  assert ref(item['receipt']['path'])==item['receipt']
  receipt=json.loads(Path(item['receipt']['path']).read_bytes())
  assert receipt['sequence_id']==item['sequence_id'] and not receipt['full46_teacher_admitted']
 plan['continuation_preparation']['teacher3407_original_five_scope_actual_progress']=five_scope_ref
 plan['runtime_summary']['teacher3407_local_five_scope_supplement']=five_scope_progress
 plan['coverage']['teacher3407'].update(
   qualified_scope='0087 six-scope numerical coverage plus preserved factor/native identities; full-cohort/source-aware consumer gate remains',
   complete_six_scope_sequence_ids=five_scope_progress['complete_six_scope_sequence_ids'],
   complete_six_scope_sequence_count=len(five_scope_progress['complete_six_scope_sequence_ids']),
   original_complete_six_scope_admission_proven_scope='single sequence 0087; full cohort not admitted',
   required_complete_six_scope_admission_scope='entire 46-sequence cohort',
   completed_five_scope_sequence_count=five_scope_progress['completed_five_scope_sequences'],
   remaining_five_scope_sequence_ids=five_scope_progress['remaining_five_scope_sequence_ids'],
   five_scope_numeric_evidence=five_scope_ref)
 d=next(row for row in rows if row['package']=='D')
 d['verified_scope']=d['verified_scope'].replace('3407仅目标/轨迹/因子这一范围合格1/46，尚未证明完整六项teacher准入。',
   '3407的0087已有单序列六项数值覆盖，缺失五项已实际完成并读回'+str(len(done))+'/46；完整46序列teacher训练准入未通过。')
 d['remaining_actions']=[s for s in d['remaining_actions'] if not s.startswith(('当前3407入口只调用','五项补验读取准备'))]
 d['remaining_actions'].append('3407原五项补验已实际完成并完整读回'+str(len(done))+'/46；其中0087与既有目标/轨迹/因子原报告汇合，具备单序列六项数值覆盖。其余已补五项序列尚待目标/轨迹报告，不能计完整teacher。按原缓存、checkpoint、数据库及1e-8逐序列推进，原始报告和来源SHA不变；完整46序列汇合及混合来源consumer尚未通过。')
 r1=next(row for row in phases if row['id']=='R1')
 r1['actions']=[s.replace('3407目标/轨迹收口后还需补原五项oracle，不能直接跳到优先级训练；保留全部已验结果和原容差。','3407目标/轨迹与原五项独立补验并行；逐数据库汇合所有检查后才进入优先级训练，保留原容差和既有结果。') for s in r1['actions']]
 item=next(item for item in queue if item['id']=='teacher3407_five_scope_supplement')
 item.update(state='first_numerical_batch_in_progress' if five_scope_progress['active'] else 'first_numerical_batch_failed_preserved' if five_scope_progress['failed'] else 'observed_first_numerical_scopes_collected',
   route='Mac external, one numerical child at a time, original CPU oracles and per-sequence input/resource admission',
   authority='Direct complete-A-K human goal covers these first missing-scope executions; pending failed-attempt retries and publication gates are not consumed or bypassed.',
   next='保持当前串行批次；每个序列完成后完整SHA读回再启动下一项，新失败保留且不自动重试。五项覆盖与完整六项teacher覆盖分别计数，0087不重复目标/轨迹计算。',
   actual_progress=five_scope_ref,completed_five_scope_sequences=len(done),complete_six_scope_sequences=five_scope_progress['complete_six_scope_sequence_ids'])
six_join_path=P/'priority-source-aware-transition/original-six-scope-join-preparation-20261029/complete-readback-and-readiness.json'
if six_join_path.exists():
 six_join=json.loads(six_join_path.read_bytes())
 for key in ('entry','controls','pilot_report','original_target_source_check','pilot_five_index'):
  assert ref(six_join[key]['path'])==six_join[key]
 assert six_join['pilot_same_database_six_scope_join'] and six_join['pilot_sequence']=='0087'
 assert six_join['original_target_assertions_preserved']==30 and six_join['wrong_bindings_rejected']==21
 assert not six_join['full46_cohort_join_executed'] and not six_join['priority_training_admitted']
 plan['continuation_preparation']['teacher3407_original_six_scope_source_join']=ref(six_join_path)
 plan['coverage']['teacher3407']['same_database_six_scope_join_evidence']=six_join['pilot_report']
 next(row for row in rows if row['package']=='D')['remaining_actions'].append('六项同库汇合器已在真实0087通过原目标来源30项断言、两类生产来源五项收据和21项错误绑定拒绝。待45+0087目标索引与46份五项收据完整收集后，执行严格46序列汇合，再进入既有groups消费准入；当前单序列验证不打开训练门槛。')
 queue.append(dict(id='teacher3407_complete_six_scope_join',state='pilot_source_join_verified_waiting_both_complete46_indexes',
   route='Mac external read-only completed evidence, no numerical rerun',
   authority='Direct A-K evidence reconciliation; no failed-experiment retry or publication grant consumed.',
   next='两侧都完整46序列后用固定SHA索引执行full46汇合；不足46、同库/模型/来源不符或原容差改变均拒绝。随后继续来源感知groups准入，保留原Linux及发布/执行门槛。',
   entry=six_join['entry']['path'],evidence=ref(six_join_path)))
source_roles_path=P/'priority-source-aware-transition/mixed-consumer-source-role-preparation-20261029/actual-source-roles-and-original-gates.json'
if source_roles_path.exists():
 source_roles=json.loads(source_roles_path.read_bytes())
 for key in ('entry','source_pins','prior_consumer_audit','input_manifest','original_trainer','original_gate'):
  assert ref(source_roles[key]['path'])==source_roles[key]
 assert source_roles['actual_runtime_source_files_full_SHA_verified']==260
 assert len(source_roles['source_role_rejection_controls'])==17 and all(r['rejected'] for r in source_roles['source_role_rejection_controls'])
 assert len(source_roles['original_gate_conditions_preserved'])==source_roles['original_gate_condition_count']==48
 assert not source_roles['combined_executed_source_map_created'] and not source_roles['source_namespace_rewritten']
 assert not source_roles['model_or_numerical_oracle_executed'] and not source_roles['priority_training_admitted']
 assert not source_roles['unchanged_legacy_consumer_compatible']
 plan['continuation_preparation']['priority_actual_mixed_source_roles']=ref(source_roles_path)
 next(row for row in rows if row['package']=='D')['remaining_actions'].append('两批实际生产源码各130份已读取前后完整SHA核对，18维特征/目标定义和原训练函数保持一致；旧消费者仍按原检查拒绝两批来源。17项来源/特征篡改控制通过，48条原条件逐项保留。接下来须实现独立版本的compact-storage消费边界并以完整六项验收连接实际双来源；本准备不生成训练manifest、不声称全程序等价或新增数值资格。')
 item=next(item for item in queue if item['id']=='priority_linux')
 item['actual_producer_source_roles']=ref(source_roles_path)
 item['source_role_boundary_status']='both130_actual_sources_full_SHA_verified_original48_predicates_preserved_consumer_adapter_still_required'
mixed_input_gate_path=P/'priority-source-aware-transition/mixed-input-evidence-preparation-v2-20261029/controls-and-readiness.json'
if mixed_input_gate_path.exists():
 mixed_input_gate=json.loads(mixed_input_gate_path.read_bytes())
 for key in ('entry','controls','actual0087_evidence'):
  assert ref(mixed_input_gate[key]['path'])==mixed_input_gate[key]
 assert mixed_input_gate['rejection_count']==len(mixed_input_gate['negative_controls_rejected'])==36
 assert mixed_input_gate['actual_producer_source_files_rechecked']==260
 assert mixed_input_gate['original_target_assertions_rechecked']==30
 assert not mixed_input_gate['priority_training_admitted'] and not mixed_input_gate['model_or_numeric_oracle_executed']
 assert not mixed_input_gate['full46_real_positive_evidence_available'] and not mixed_input_gate['original48_full_consumer_conditions_executed']
 pilot=json.loads(Path(mixed_input_gate['actual0087_evidence']['path']).read_bytes())
 assert pilot['totals']==dict(sequences=1,events=20,groups=2247,labels=17307,factor_rows=442)
 assert pilot['actual_verifier_source_counts']=={'restored112_payload_cache':1}
 assert pilot['pilot_only'] and not pilot['complete46_input_evidence_joined']
 assert not pilot['groups_reexported'] and not pilot['training_manifest_created']
 plan['continuation_preparation']['priority_mixed_input_evidence_boundary']=ref(mixed_input_gate_path)
 next(row for row in rows if row['package']=='D')['remaining_actions'].append('混合来源训练输入证据汇合入口已用真实0087核对20事件、2247组、17307标签、442因子及原六项报告，36项缺失/篡改拒绝通过；完整模式严格要求当前45+1验证器来源和46序列，不复用旧停止任务报告来凑数。该入口不重新生成groups、不改原报告，也不生成训练manifest；须等两侧完整46序列，再补消费接口的原48条件及Linux准入。')
 item=next(item for item in queue if item['id']=='priority_linux')
 item['mixed_input_evidence_boundary']=ref(mixed_input_gate_path)
 item['mixed_input_boundary_status']='actual0087_join_and36_rejections_passed_full46_and_consumer_integration_pending'
 item['mixed_input_boundary_entry']=mixed_input_gate['entry']
numeric_lineage_path=P/'priority-source-aware-transition/original-numeric-lineage-20261029.json'
if numeric_lineage_path.exists():
 numeric_lineage=json.loads(numeric_lineage_path.read_bytes())
 assert ref(numeric_lineage['entry']['path'])==numeric_lineage['entry']
 for source in list(numeric_lineage['sources'].values())+list(numeric_lineage['original_five_scopes'].values()):
  assert ref(source['path'])==source
 assert numeric_lineage['original_helper_function_count']==17
 assert numeric_lineage['numerical_and_assertion_AST_preserved']
 assert len(numeric_lineage['original_five_scopes'])==5
 assert len(numeric_lineage['source_tamper_controls'])==7 and all(r['rejected'] for r in numeric_lineage['source_tamper_controls'])
 assert not any(numeric_lineage[k] for k in ['tolerances_changed','numerical_oracle_executed','model_executed','full46_numerical_evidence_established','priority_training_admitted','old_receipt_kind_fabricated','full_program_equivalence_claimed'])
 plan['continuation_preparation']['priority_original_numerical_source_lineage']=ref(numeric_lineage_path)
 next(row for row in rows if row['package']=='D')['remaining_actions'].append('旧priority要求的最终teacher冻结链已与当前compact验收器逐源码核对：17个辅助函数完全一致，两个verify_database仅报告kind不同，数值及断言AST不变；五项补验对应原最终模型冻结来源，结构只增加compact schema标识。7项源码篡改被拒绝。本项只解决数值来源对应，完整46序列结果、读取适配层证据及新消费接口48条件仍须齐全，旧报告不改写。')
 item=next(item for item in queue if item['id']=='priority_linux')
 item['original_numeric_source_lineage']=ref(numeric_lineage_path)
 item['numeric_source_lineage_status']='17_helpers_and_two_numeric_loops_preserved_original_five_scope_sources_bound_no_numeric_rerun'
portable_reader_path=P/'priority-source-aware-transition/portable-evidence-reader-readiness-20261029.json'
if portable_reader_path.exists():
 portable=json.loads(portable_reader_path.read_bytes())
 for key in ('controls','catalog','staging'):
  assert ref(portable[key]['path'])==portable[key]
 for source in portable['source_files']:
  assert ref(source['path'])==source
 controls=json.loads(Path(portable['controls']['path']).read_bytes())
 assert controls['same_report_result_after_relocation'] and controls['all_consumption_file_opens_below_relocated_root']
 assert controls['negative_control_count']==28 and controls['all_negative_controls_rejected']
 assert portable['actual0087_totals']==dict(sequences=1,events=20,groups=2247,labels=17307,factor_rows=442)
 assert portable['source_paths_opened']==0 and not portable['original_JSON_bytes_rewritten']
 assert not any(portable[k] for k in ('complete46_real_evidence_available','all_original48_consumer_conditions_executed','Linux_runtime_qualified','priority_training_admitted','numerical_oracle_or_model_executed','publication_or_remote_task_changes'))
 plan['continuation_preparation']['priority_portable_preserved_evidence_reader']=ref(portable_reader_path)
 next(row for row in rows if row['package']=='D')['remaining_actions'].append('证据消费路径已做真实0087本地迁移检查：327份原字节文件31,804,996字节通过SHA，原JSON绝对路径仅作为来源标识；读取限定在显式映射目录，28项篡改/缺项检查拒绝，单序列仍不能满足完整46门槛。首次软件检查遗漏stdout已在新映射补齐并保留旧记录。此项未执行数值oracle或Linux训练，完整46实际输入与原48条件的消费入口、冻结训练/导出来源及适用发布执行准入仍待完成。')
 item=next(item for item in queue if item['id']=='priority_linux')
 item['portable_evidence_reader']=ref(portable_reader_path)
 item['portable_reader_status']='actual0087_local_relocation_and28_rejections_passed_no_full46_or_Linux_training_admission'
if continuation:
 plan['post_live_continuation']=dict(pointer=ref(continuation_path),**continuation)
 plan['source_transfer_admission']=source_transfer['resource_admission']
plan['continuation_preparation']['new_numeric_acceptance']=current_step['new_numeric_acceptance']
plan['continuation_preparation']['new_experiment_launched']=current_step['new_numeric_run_started']
plan['continuation_preparation']['numeric_experiment_launched']=current_step['new_numeric_run_started']
plan['continuation_preparation']['source_only_transfer_launched']=current_step['new_source_transfer_started']
operating=apply_operating_overlay(plan, rows, phases, queue)
assert len({r['id'] for r in queue})==len(queue)
for x in queue:
 for key in ('entry','collector'):
  if key in x:assert Path(x[key]).is_file(),x[key]
(P/'publication-readiness-plan.json').write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n')
if not operating:
 md=['# Recover Before Fuse：到论文证据齐备的执行计划','',f'更新：{plan["at"]}。当前尚未达到原A–K的论文收口门槛；以下保留全部范围，不用局部通过代替完整方法。','',
 '既有来源审计已核对61份关键回执/直接报告，共7,187,925字节，完整SHA均通过；本次保留该审计及时间，不重复计为新数值验收。当前平台和112另有带时间戳的只读记录。','',
 '## 当前关键状态','',
 '| 路径 | 已验收 | 在途或阻碍 |','|---|---|---|',
 '| teacher1337 | 10/46；1055事件、832675标签、29333因子 | '+('0010原4小时超时，28份小文件已完整读回；'+source_state_text if terminal0010 else '0010正在完整验收' if running0010 else '0010已终态待完整收集')+'；余36序列，含本次0010 |',
 '| teacher3407 | '+('完整六项数值覆盖1/46（0087）；缺失五项已补'+str(five_scope_progress['completed_five_scope_sequences'])+'/46' if five_scope_progress else '目标/轨迹/因子1/46（0087）；完整六项准入尚未证实')+' | 3090四路继续目标/轨迹；Mac串行补原五项；完整训练准入未通过 |',
 '| 主森林2027 | 6/46 | 40序列完整重跑已授权；A100当前无物理不重叠四卡 |',
 '| V2V完整回放 | 5/81单元 | 单元5容量失败；354/1993姿态仍不通过原刚体门槛 |',
 '| SparseCoop | 原Linux两端64batch/384样本完整字节、布局、RNG一致 | 原192worker和八卡模型资格未通过，完整训练未完成 |',
 '| 输入/模型 | SPD677744行，V2V2364754行既有独立资格及来源桥接 | 按正式路径补适用性，不重复合格训练 |','',
 '## 执行批次','']
 def wall_text(seconds):
  if seconds is None:return '未知'
  value=int(seconds)
  return str(value//3600)+'小时'+str(value%3600//60)+'分'+str(value%60)+'秒'
 runtime_notes=['### 本轮实际运行时长与阶段','',
  '平台/112采样时间：'+live['at']+'；各CPU记录保留自己的采样时间。初始化、下载与数值时间没有完整分段的部分保持未知，不把创建或排队时间当计算时间。','',
  '| 路径 | 当前阶段 | 本次已运行墙钟 | CPU累计/增量 |', '|---|---|---|---|',
  '| teacher3407 | 四路原始标签独立重算 | 平台执行'+wall_text(live['tasks']['teacher3407']['platform_wall_seconds'])+'；数值各路'+ ' / '.join(k+':'+wall_text(v['numeric_wall_seconds']) for k,v in sorted(live['tasks']['teacher3407']['per_sequence_CPU'].items()))+' | '+ '；'.join(k+': '+str(round(v['CPU_seconds'],2))+'秒，末次'+str(round(v['CPU_delta_seconds'],2))+'/'+str(round(v['delta_wall_seconds'],2))+'墙钟秒' for k,v in sorted(live['tasks']['teacher3407']['per_sequence_CPU'].items()))+' |',
  '| 0010本次已失败 | 原4小时到期，证据已保存 | 最终'+wall_text(live0010['wall_seconds'])+' | 终态后CPU累计未知；早先样本不冒充最终值 |']
 if source_transfer:
  latest=source_transfer.get('latest_stream_progress') or {}
  runtime_notes += ['| rank'+str(source_transfer['rank'])+'来源传输 | 归档流式读取和SHA；非数值计算 | '+wall_text(source_transfer['wall_seconds'])+' | reader '+str(source_transfer['local_processes'][str(source_transfer['source_child_PID'])]['CPU_seconds'])+'秒；累计增量单列于原记录 |',
                   '', '传输最新生产时间：'+str(source_transfer.get('progress_observation_BJT'))+'；压缩字节'+str(latest.get('compressed_bytes'))+'/'+str(latest.get('expected_archive_bytes'))+'。整包和全部成员尚未终态收口时，不增加数值合格序列。']
 if production_observation:
  runtime_notes += ['', 'teacher3407最后可见事件计数（旧记录保留原时间，并非本轮新增）：'+ '；'.join(k+' '+str(v['progress']['completed_events'])+'/'+str(v['progress']['total_events'])+'，'+v['server_received_BJT'] for k,v in sorted(production_observation['per_sequence_latest_actual_counts_with_age'].items()))+'。',
                    '与上次平台核验相比的新事件计数：'+json.dumps(production_observation['new_progress_since_previous_platform_observation'],ensure_ascii=False)+'。CPU增长不能证明有效计算，当前调用栈不可得，任务ETA未知。']
 if five_scope_progress:
  runtime_notes += ['', 'teacher3407本机五项补验快照：'+five_scope_progress['at']+'。已完整读回'+str(five_scope_progress['completed_five_scope_sequences'])+'/46，六项数值覆盖序列：'+','.join(five_scope_progress['complete_six_scope_sequence_ids'])+'；这不等于完整46序列teacher训练准入。', '',
    '| 序列 | 状态 | 五项执行墙钟 | CPU累计 |', '|---|---|---|---|']
  for value in five_scope_progress['completed']:
   runtime_notes.append('| '+value['sequence_id']+' | 五项通过并完整SHA读回 | '+str(round(value['measured']['wall_seconds'],3))+'秒 | '+str(round(value['measured']['CPU_seconds'],3))+'秒 |')
  for value in five_scope_progress['active']:
   runtime_notes.append('| '+value['sequence_id']+' | '+value['phase']+'；已完成'+str(len(value['completed_scopes']))+'/5 | 本次已运行'+wall_text(value['wall_seconds'])+'；数值'+wall_text(value['numeric_wall_seconds'])+' | '+(str(round(value['latest_progress']['CPU_seconds'],3))+'秒（该进度记录时）' if value['latest_progress'] else '未知')+' |')
 md += runtime_notes+['']
 for r in phases:
  md += [f'### {r["id"]} {r["name"]}','']+['- '+a for a in r['actions']]+['','完成条件：'+'；'.join(r['exit'])+'。','时间：'+r['eta']+'。','']
 md += ['## 已有控制与待执行准备','',
 'V2V已只读核对272个已提交事件：74个合并事件带来882761个前缀增量，最终970694个前缀中归档占96.36%。这是已提交审计的容量轨迹，失败事务精确计数仍未实测。单事务诊断入口、完整产物收集器及2,500,054字节源包已准备；151源码、7985输入成员和原数据库完整读回通过，29项入口与18项观察器软件控制通过。具体发布及一次诊断批准仍待回复，实际Linux准入与失败事务尚未运行。恢复数据库的新进程使用冷缓存，不能代替完整序列修复验收。',
 '压缩存储不改变原逻辑预算。若原上限确实不可行，应保留不可行结果；不能通过扩大上限或删除计费历史把失败变成合格。',
 'Long-SCOPE本轮重新核对原作者论文页面和两个GitHub精确查询，未找到可核验作者实现或checkpoint；这是有界检索结果，不证明公开资产不存在。原生复现门槛仍未关闭。','',
 'M3已区分旧controlled失败与后准备的单线程BLAS候选：旧19份终态文件再次完整SHA核验，候选登记的112目录仍不存在。112现有11份原源码全部匹配，不能把Mac工作树10/11的历史观察套用于112。4份18,924字节暂存文件、完整收集器和10项收集控制已准备；一次专项批准待回复。原21序列3316帧逐字节标准保留，尚无新数值验收。','',
 '0010于11:33:41因原4小时上限退出，末次轨迹100/124；28份小文件完整SHA通过，工作数据库只完成112远端SHA并保留。既有完整0078对照的快照缓存结果一致，但863.08秒变为874.55秒，未证明提速，因此不直接部署为0010修复。来源当前状态：'+source_state_text+'；'+source_next if terminal0010 else '', '',
 'JSON解析缓存的完整0078对照及独立读回已通过：40事件26352标签全部摘要字节和原完整报告一致；实测761.17秒，历史原验收器863.08秒。观察耗时减少约11.8%，不是同时或隔离成本比较；没有新增合格teacher序列。' if prefix_control and prefix_control['independent_readback'] else 'JSON解析缓存控制状态：'+prefix_control['state'] if prefix_control else '', '',
 '后续逐树一次解析候选仅替换三处重复JSON解析，反向AST核验所有原断言、遍历和数值表达式不变；3份完整合成轨迹、17项非法输入和3项来源绑定控制通过。完整0078控制状态：'+jumps_control['state']+'；0010未重跑，原4小时和专项授权门槛保留。' if jumps_control else '', '',
 '逐树一次解析的完整0078已独立读回：40事件26352标签全部一致，635.63秒、CPU累计628.80秒；历史基线863.08秒，观察减少26.4%，非同时或隔离比较。0010新入口20份小文件186891字节完整SHA、29项授权/资源拒绝检查已通过，专项暂存和一次重跑请求待回复；0010是否能在原4小时内完成尚未证明。' if retry0010_readiness.exists() else '', '',
 '固定0002事件3新增有限支持独立证据：原四节点前驱有10个合法身份类，恢复关闭在事件2允许7类，下一边界仅保留1类。两种独立枚举最大差2.78e-17；该事件选回的历史类不同，但选中状态载荷2104字节、28个当前输出完全相同。该例保留为算法历史类恢复，不作为当前输出恢复、真实遮挡或质量收益案例。未完整枚举35节点合并组件，未重跑模型或做GT择例。' if fixed_support_refs else '', '',
 'teacher3407既有本地对照：原版标签阶段完成20事件17307标签的原1e-8检查后，在附加的跨平台汇总精确比较失败。7份文件完整SHA保留，返回报告未在断言前保存，具体差异未知；候选与轨迹阶段未启动。修正补丁保留同机逐标签精确比较和所有原数值检查，13项报告控制通过，一次重跑请求待回复。该失败不改变0087已有资格，也不证明优化有效。' if teacher_parser else '', '',
 '0000封存审计完整SHA复核：第126–150事件有10090标签；如果原见证一致性检查成立，原两棵树构造至少检查119680236条前缀，是前25事件的约2.74倍。它说明25事件日志间隔内工作量不均，不能定位活worker当前栈或证明有效计算。' if teacher_parser else '', '',
 'V2V既有1993帧报告与冻结调用链交叉审计：1098帧通过刚体门槛却在额外往返角点超差，107帧刚体拒绝但往返角点无超差。原来源矩阵1e-5、后加通用逆姿态1e-6与作者float32单次投影的合同分别保留；本次没有重新计算矩阵、运行指标或放行原生输入。实际单向转换的完整资格仍待完成。' if pose_contract.exists() else '', '',
 '本轮动作分类：'+current_step['classification']+'。'+current_step['reason']+' 既有已完成控制仅复用，不重新计为本轮启动。','',
 '第一阶段全部13配置、10项指标图已核对65份来源SHA、130个原报告标量和130个实际SVG点位，并完成PNG目视检查；M3种子2027历史失败及M4负结果保留。该项只完成论文呈现准备，新增科学验收数为0。' if all_config_figure.exists() else '', '',
 '优先级后续来源连接器已准备：原135份consumer源码和46份序列化收据SHA通过；现有46个groups共1372565166字节可在完整数值汇总后复用，避免重复导出。15项边界控制通过，保持45份新报告与0087各自来源。完整连接、完整teacher准入和训练尚未执行；Linux及专项授权门槛保留。' if priority_transition.exists() else '', '',
 '46个已有groups的完整来源与格式检查已实际完成：1004381组、5560061标签、1372565166字节，读取前后全SHA及原冻结读取器全部通过；墙钟22.254秒、CPU累计17.849秒，非正式隔离成本测量。原37拟合/9holdout划分复核通过；本项未重算teacher目标，新增数值合格序列为0，完整数值连接、Linux准入和训练仍待完成。' if priority_groups_readback.exists() else '', '',
 '优先级原接口审计：冻结consumer与两批实际teacher生产源码分别有2份、5份文件SHA不同，原来源角色检查均正确拒绝；48条原准入条件已逐条提取，原主森林3407语义、字节、最终模型和checkpoint链完整读回一致。需补混合来源compact-storage消费准入，不能把来源检查通过或46份groups完好冒充目标验收。未改冻结consumer、未执行训练或重试旧失败。' if priority_interface.exists() else '', '',
 ('覆盖审计确认：现有3090入口负责目标/搜索轨迹、因子和原生流，需另补203维因果特征、结构、因果历史、新状态及动作。补验现已在Mac按原数据和1e-8执行，完成并完整读回'+str(five_scope_progress['completed_five_scope_sequences'])+'/46；0087与既有目标报告汇合，补齐六项数值覆盖。完整46序列与混合来源consumer仍待收口，现有远端任务未改动。' if five_scope_progress else '完整teacher覆盖审计发现：当前3407入口及已验0087只覆盖目标/搜索轨迹、因子和原生流，未执行原六项入口中的203维因果特征、结构、因果历史、新状态及动作五项。因此45份新报告收齐仍不能进入训练。已为46序列绑定原数据库/模型/cache和五个冻结oracle，15项篡改请求均被拒绝；这只是补验准备，没有新增数值合格或修改现有任务。') if remaining_scope_path.exists() else '', '',
 '## 全部A–K待办与完成门槛','']
 for r in rows:
  md += [f'### {r["package"]}. {r["name"]}','','现有证据：'+r['verified_scope'],'']+['- '+a for a in r['remaining_actions']]+['','验收：'+'；'.join(r['exit_gates'])+'。','资源：'+r['resource']+'。','']
 md += ['## 当前可执行顺序与授权','',
 '1. '+next0010+'。teacher3407现有四路继续；'+eta0010+'。',
 '2. '+source_next+'。M3等其他112任务还需考虑当前传输及新鲜资源，不能仅按0010退出判断可运行。',
 '3. 主森林2027只在A100物理四卡真正空闲后执行已批准尝试。'+a100_summary+'。',
 '4. 并行准备SparseCoop原loader集成、V2V容量/姿态诊断和M3严格复现候选。已有成功控制不重复。新包发布、新失败重跑仍按具体授权门槛。',
 '5. 每个种子/支持域完整teacher通过后接priority；不得把普通源码检查或原生一步资格当训练/科学验收。',
 '6. 正式资源测量独占隔离环境，避免当前CPU验收污染成本比较。','',
 '不指定虚构总完成日期或百分比：46序列、81单元、13逻辑配置、资源重复和公开训练不能相加。每轮分别报告本次墙钟时间、阶段、生产证据时间、CPU累计与增量；ETA缺可靠依据时写未知。','',
 '## 论文判定','',
 '两数据集主表、强单端/同势Top-K/同资源MHT比较、恢复独立价值、真实因果案例和全部统计成本证据同时齐备，才关闭原Goal。SPD保持已见探索性，V2V披露已知重叠。若实际结果不支持恢复优势，保留负结果并调整主张；不能承诺实验完成就一定被期刊或会议接收。','',
 '## 可核验文件','',
 '- [机器可读执行计划]('+str(P/'publication-readiness-plan.json')+')',
 '- [61份证据SHA与覆盖复核]('+str(P/'verified-evidence-and-scoped-coverage.json')+')',
 '- [本轮实时平台和112记录]('+str(live_path)+')',
 '- [V2V容量观察器与已有272事件轨迹]('+str(observer)+')',
 '- [V2V单失败事务入口、包与完整收集器]('+str(single_event)+')',
 '- [Long-SCOPE原作者资产复核]('+str(asset)+')',
 '- [M3两次入口身份与112原源码核对]('+str(m3_audit)+')',
 '- [M3单次严格复现执行合同]('+str(m3_contract)+')',
 '- [原始A–K目标]('+plan['goal_source']['path']+')',
 '- [正式实验合同]('+plan['formal_contract']['path']+')','']
(P/'publication-readiness-plan.md').write_text(render_operating_plan(plan, rows, phases) if operating else '\n'.join(md))
print(json.dumps({'plan':str(P/'publication-readiness-plan.md'),'packages':len(rows),'milestones':len(phases),'execution_items':len(queue),'goal_complete':False},ensure_ascii=False))
