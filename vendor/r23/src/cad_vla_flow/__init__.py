"""Standalone flow-matching extension for the CAD-VLA project."""

__version__ = "3.3.3-r21-dense1088"

# Configuration/monitor tools must not import CUDA, the dataset and the CAD
# executor just to import a dependency-free contract. Public names stay intact.
_PUBLIC_MODULES = {
    "FusionFlowMatchingDataset": "dataset", "CADFlowMatchingSmokeModel": "causal_model",
    "ActionSpace": "action_contract", "StrictProfileCompiler": "profile_compiler",
    "ProfileFlowCapacity": "profile_flow", "ProfileFlowConfig": "profile_flow",
    "ProfileSketchFlow": "profile_flow", "ProfileGeometryFSQ": "profile_geometry_fsq",
    "ProfileCapacity": "profile_schema", "ProfileSchema": "profile_schema",
    "SupportPlane": "profile_schema",
}


def __getattr__(name):
    if name not in _PUBLIC_MODULES:
        raise AttributeError(name)
    from importlib import import_module
    value = getattr(import_module(f"cad_vla_flow.{_PUBLIC_MODULES[name]}"), name)
    globals()[name] = value
    return value

__all__ = [
    "__version__",
    "ActionSpace",
    "CADFlowMatchingSmokeModel",
    "FusionFlowMatchingDataset",
    "ProfileCapacity",
    "ProfileFlowCapacity",
    "ProfileFlowConfig",
    "ProfileGeometryFSQ",
    "ProfileSchema",
    "ProfileSketchFlow",
    "StrictProfileCompiler",
    "SupportPlane",
]
