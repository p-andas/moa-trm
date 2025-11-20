import importlib
import inspect
import os
import sys
from pathlib import Path


def _resolve_module_path(module_path: str, prefix: str) -> str:
    """Resolve module path, allowing absolute paths such as 'MoA.*' or 'models.*'."""
    if module_path.startswith(prefix):
        return module_path
    root_package = module_path.split(".")[0]
    if root_package in {"MoA", "models"}:
        return module_path
    return prefix + module_path


def _ensure_project_root_in_path():
    """Ensure the project root (TinyRecursiveModels/) is in sys.path for MoA imports."""
    # Try to find the project root by looking for common markers
    current_file = Path(__file__).resolve()
    # utils/functions.py -> project root
    project_root = current_file.parent.parent
    
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)


def load_model_class(identifier: str, prefix: str = "models."):
    module_path, class_name = identifier.split('@')
    
    # Resolve the module path
    resolved_path = _resolve_module_path(module_path, prefix)
    
    # If importing from MoA package, ensure project root is in path
    if resolved_path.startswith("MoA."):
        _ensure_project_root_in_path()

    # Import the module
    module = importlib.import_module(resolved_path)
    cls = getattr(module, class_name)
    
    return cls


def get_model_source_path(identifier: str, prefix: str = "models."):
    module_path, class_name = identifier.split('@')
    
    # Resolve the module path
    resolved_path = _resolve_module_path(module_path, prefix)
    
    # If importing from MoA package, ensure project root is in path
    if resolved_path.startswith("MoA."):
        _ensure_project_root_in_path()

    module = importlib.import_module(resolved_path)
    return inspect.getsourcefile(module)
