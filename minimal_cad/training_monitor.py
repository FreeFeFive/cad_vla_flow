"""Opt-in TensorBoard logging; diagnostic losses preserve the training RNG."""
from contextlib import contextmanager
import torch
from .data import collate_rows


@contextmanager
def fixed_diagnostic_rng(model, seed=20260920):
    device = next(model.parameters()).device
    devices = [device.index or 0] if device.type == 'cuda' else []
    training = model.training
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        model.eval()
        try:
            yield
        finally:
            model.train(training)


@torch.no_grad()
def diagnostic_losses(model, data, stage, weights, max_rows=0):
    """Row-averaged teacher-conditioned objective, not autonomous accuracy.

    Evaluate each row separately so masked scalar denominators and class
    weights have the same interpretation regardless of validation batch size.
    Does not advance RowBatches.pending or the optimizer sampling generator.
    """
    result = {}
    row_count = min(len(data.rows), max_rows) if max_rows else len(data.rows)
    if row_count <= 0:
        raise ValueError("diagnostic loss requires at least one row")
    with fixed_diagnostic_rng(model):
        for index in range(row_count):
            row = data.rows[index]
            batch = collate_rows([row], device=data.device)
            output = model(batch['features'], teacher=batch['targets'])
            loss, parts = (model.discrete_loss(output, batch['targets'], class_weights=weights)
                           if stage == 'discrete' else model.flow_loss(output, batch['targets']))
            for key, value in {'total': loss, **parts}.items():
                result[key] = result.get(key, 0.) + float(value) / row_count
    result["diagnostic_rows"] = row_count
    return result


def log_scalars(writer, prefix, values, step):
    for key, value in values.items():
        if isinstance(value, dict):
            log_scalars(writer, prefix + '/' + key, value, step)
        elif isinstance(value, (float, int)):
            writer.add_scalar(prefix + '/' + key, value, step)
