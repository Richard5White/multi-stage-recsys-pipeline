#!/usr/bin/env python
"""Read-only environment audit for the core recommender pipeline."""

from __future__ import annotations

import importlib
import json
import sys


MODULES = {
    "torch": "torch",
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "scipy": "scipy",
    "faiss": "faiss-cpu",
    "duckdb": "duckdb",
    "yaml": "PyYAML",
    "pytest": "pytest",
}


def main() -> None:
    report = {"python": sys.version, "packages": {}}
    for module_name, package_name in MODULES.items():
        try:
            module = importlib.import_module(module_name)
            report["packages"][package_name] = {
                "ok": True,
                "version": getattr(module, "__version__", "unknown"),
                "path": getattr(module, "__file__", "unknown"),
            }
        except Exception as exc:
            report["packages"][package_name] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}"
            }
    try:
        import torch
        report["cuda"] = {
            "available": torch.cuda.is_available(),
            "torch_cuda": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
            "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    except Exception as exc:
        report["cuda"] = {"available": False, "error": str(exc)}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
