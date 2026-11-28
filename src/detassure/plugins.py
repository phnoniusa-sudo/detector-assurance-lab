"""Optional private-core loader.

The public showcase runs fully on its own. When the private ``detassure_core``
package is installed it may provide:

* ``policy() -> dict``                       tuned gate policy (same schema as DEFAULT_POLICY)
* ``extra_measurements(ctx) -> dict``        additional metrics, e.g. segment deltas
* ``rubric(gate_result, measurements) -> dict``  assurance scoring

Set ``DETASSURE_NO_CORE=1`` to force the public defaults.
"""

from __future__ import annotations

import importlib
import os
from types import ModuleType


def load_core() -> ModuleType | None:
    if os.environ.get("DETASSURE_NO_CORE") == "1":
        return None
    try:
        return importlib.import_module("detassure_core")
    except ImportError:
        return None


def core_status() -> dict:
    core = load_core()
    if core is None:
        return {"core": "not installed (public defaults in use)"}
    return {"core": "installed", "version": getattr(core, "__version__", "?")}
