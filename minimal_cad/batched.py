"""Bounded GPU batches; exact dataset metrics are computed from CPU outputs."""
from __future__ import annotations
import math
import torch
from .data import collate_rows
from .metrics import discrete_metrics, physical_metrics, topology_matches


def tensor_cat(values):
    first = values[0]
    if isinstance(first, torch.Tensor):
        return torch.cat([value.detach().cpu() for value in values], dim=0)
    if isinstance(first, dict):
        return {key: tensor_cat([value[key] for value in values]) for key in first}
    if any(value != first for value in values):
        raise ValueError('Batch metadata differs')
    return first


class RowBatches:
    def __init__(self, rows, device, batch_size, *, sampler=None):
        if not rows or batch_size < 1:
            raise ValueError('Nonempty rows and positive batch size required')
        self.rows, self.device, self.batch_size = rows, device, batch_size
        self.pending = []
        self.epochs = 0
        self.shard_pending = []
        self.active_shard_rows = None
        self.active_shard_pending = []
        self.sampler = sampler
        if sampler is not None and sampler.row_count != len(rows):
            raise ValueError('Sampler and training rows differ')

    def next(self):
        if self.sampler is not None:
            indices = self.sampler.next_indices(self.batch_size)
            return collate_rows([self.rows[i] for i in indices], device=self.device)
        if hasattr(self.rows, 'descriptors') and hasattr(self.rows, 'shard_rows'):
            return self._next_sharded()
        if not self.pending:
            self.pending = torch.randperm(len(self.rows)).tolist()
            self.epochs += 1
        indices, self.pending = self.pending[:self.batch_size], self.pending[self.batch_size:]
        return collate_rows([self.rows[i] for i in indices], device=self.device)

    def _next_sharded(self):
        if not self.active_shard_pending:
            if not self.shard_pending:
                self.shard_pending = torch.randperm(len(self.rows.descriptors)).tolist()
                self.epochs += 1
            shard_index, self.shard_pending = self.shard_pending[0], self.shard_pending[1:]
            self.active_shard_rows = self.rows.shard_rows(shard_index)
            self.active_shard_pending = torch.randperm(len(self.active_shard_rows)).tolist()
        indices = self.active_shard_pending[:self.batch_size]
        self.active_shard_pending = self.active_shard_pending[self.batch_size:]
        return collate_rows(
            [self.active_shard_rows[index] for index in indices], device=self.device
        )

    def for_each(self):
        """Yield every original row exactly once without advancing training RNG."""
        for start in range(0, len(self.rows), self.batch_size):
            yield collate_rows(self.rows[start:start+self.batch_size], device=self.device)

    def sampling_receipt(self):
        if self.sampler is not None:
            return self.sampler.receipt()
        return dict(policy='legacy_shuffled_rows_without_replacement', rows=len(self.rows),
                    epochs=self.epochs, evaluation='all_original_rows_once_in_original_order')


def tolerance_metrics(final, target, physical, *, profile_mm, distance_mm):
    if not all(math.isfinite(x) and x > 0 for x in (profile_mm, distance_mm)):
        raise ValueError('Tolerances must be positive finite millimetres')
    topology = topology_matches(final, target)
    # Scalar UV comparison is meaningful only in the exact target frame. An
    # equivalent support with a different UV basis needs geometric comparison.
    same_frame = final['pointer'].eq(target['pointer'])
    feature = same_frame.clone()
    for name in ('operation','extent','direction'):
        feature &= final[name].eq(target[name])
    records = []
    for i, error in enumerate(physical['per_task']):
        p, d = error['profile_final_max_error_mm'], error['distance_final_error_mm']
        p_numeric = math.isfinite(p) and p <= profile_mm
        d_numeric = math.isfinite(d) and d <= distance_mm
        profile = p_numeric and bool(topology[i]) and bool(same_frame[i])
        distance = (d_numeric and bool(final['direction'][i] == target['direction'][i])
                    and bool(final['extent'][i] == target['extent'][i]))
        records.append(dict(profile_numeric_within_tolerance=p_numeric,
            distance_numeric_within_tolerance=d_numeric, profile_module_within_tolerance=profile,
            distance_module_within_tolerance=distance, same_support_frame=bool(same_frame[i]),
            action_parameters_within_tolerance=profile and distance and bool(feature[i])))
    keys = [k for k in records[0] if k != 'same_support_frame']
    return dict(profile_tolerance_mm=profile_mm, distance_tolerance_mm=distance_mm,
        comparison='inclusive_max_absolute_active_coordinate_error_mm_not_surface_Hausdorff',
        scope='parameter_match_requires_structure_and_same_UV_frame; CAD_execution_separate',
        tasks=len(records), **{key+'_count':sum(r[key] for r in records) for key in keys},
        per_task=records)


@torch.no_grad()
def evaluate_rows(model, data, *, with_flow, save_predictions=False, executor_spec=None,
                  profile_tolerance_mm=0.5, distance_tolerance_mm=0.5):
    model.eval()
    free_outputs, conditional_outputs, finals, oracles, coarse_oracles = [], [], [], [], []
    targets, scales = [], []
    def cpu_output(output):
        result = {key: ({k:v.detach().cpu() for k,v in value.items()} if isinstance(value,dict) else value)
            for key,value in output.items() if key in (
                'pred','logits','raw_logits','grammar_constrained','deterministic_fields','decode_policy')}
        result['context'] = {k:v.detach().cpu() for k,v in output.get('context',{}).items()
                             if k == 'curve_type_grammar_repair_mask'}
        return result
    for batch in data.for_each():
        feat, target = batch['features'], batch['targets']
        free = model(feat)
        conditional = model(feat, teacher=target)
        final = model.sample_flow(free) if with_flow else free['pred']
        free_outputs.append(cpu_output(free))
        conditional_outputs.append(cpu_output(conditional))
        finals.append({k:v.detach().cpu() for k,v in final.items()})
        targets.append({k:v.cpu() for k,v in target.items()})
        scales.append(feat['scale'].cpu())
        if with_flow:
            oracle = model.sample_flow(conditional, codes_from=target)
            coarse = dict(oracle)
            coarse['profile_values'] = model.quantizers.decode_profile(target['profile_codes'],
                torch.zeros_like(target['profile_residual_latent']), target['profile_active_mask'].bool())
            coarse['distance_mm'] = model.quantizers.decode_distance(target['distance_code'],
                torch.zeros_like(target['distance_residual_latent']), target['direction'], feat['scale'])
            oracles.append({k:v.cpu() for k,v in oracle.items()})
            coarse_oracles.append({k:v.cpu() for k,v in coarse.items()})
    free, conditional, final, target = map(tensor_cat, (free_outputs,conditional_outputs,finals,targets))
    scale = torch.cat(scales)
    result = dict(free=discrete_metrics(free, target, executor_spec=executor_spec),
        gt_parent_diagnostic=discrete_metrics(conditional, target, executor_spec=executor_spec),
        gt_parent_diagnostic_not_autonomous=True,
        free_prediction_inputs='observation_features_only_no_gt_parents_or_codes',
        free_geometry=physical_metrics(free['pred'], final, target, scale))
    result['tolerance'] = tolerance_metrics(final, target, result['free_geometry'],
        profile_mm=profile_tolerance_mm, distance_mm=distance_tolerance_mm)
    if with_flow:
        result['gt_code_flow_diagnostic'] = physical_metrics(
            tensor_cat(coarse_oracles), tensor_cat(oracles), target, scale)
    if save_predictions:
        result['predictions'] = [dict(sample_id=row['metadata']['sample_id'],
            prediction={k:v[i].tolist() for k,v in final.items()}) for i,row in enumerate(data.rows)]
    return result
