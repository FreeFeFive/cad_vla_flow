"""Public model import for the checkpoint-breaking causal decoder.

The former four-slot parallel decoder was intentionally removed.  Keeping
this tiny import module preserves the package's public import path without
leaving a second executable architecture that launch scripts could select by
accident.
"""

from cad_vla_flow.action_contract import ActionSpace
from cad_vla_flow.causal_model import (
    CADFlowMatchingSmokeModel,
    CausalCADFlowMatchingModel,
)

__all__ = [
    "ActionSpace",
    "CADFlowMatchingSmokeModel",
    "CausalCADFlowMatchingModel",
]
