"""Scoped workarounds for the installed DeepSpeed training runtime."""

import logging
import threading

import torch

logger = logging.getLogger(__name__)


class GraphTaskParameterCounter:
    """Reuse DeepSpeed's exact used-parameter count within one autograd task.

    DeepSpeed 0.18.5 scans the same immutable parameter list in every ZeRO-1/2
    gradient hook. Reachability is fixed for a graph task: another backward,
    including a nested reentrant checkpoint backward, has a different task ID.
    Keep the original reachability test, rather than assuming every parameter
    is used. Autograd's completion callback releases each cached list/count.

    Only use this with DeepSpeed's parameter lists captured at hook creation;
    mutating those lists during backward is not supported.
    """

    def __init__(self, original):
        self.original = original
        self._local = threading.local()

    def __call__(self, parameters):
        task = torch._C._current_graph_task_id()
        if task < 0:
            return self.original(parameters)
        cache = getattr(self._local, "cache", None)
        if cache is None:
            cache = self._local.cache = {}
        key = (task, id(parameters))
        entry = cache.get(key)
        if entry is not None and entry[0] is parameters:
            return entry[1]

        count = self.original(parameters)
        # Capture this thread's dictionary: completion may run on another thread.
        try:
            torch.autograd.Variable._execution_engine.queue_callback(lambda: cache.pop(key, None))
        except RuntimeError:
            return count  # Preserve the original path if callbacks are unavailable.
        cache[key] = (parameters, count)
        return count


def set_deepspeed_parameter_count_cache(enabled: bool) -> bool:
    """Toggle the in-process ZeRO-1/2 workaround; never edit site-packages.

    Returns whether the workaround is active. Restrict it to the version whose
    hook implementation was checked; other versions keep their original code.
    """
    import deepspeed
    from deepspeed.runtime.zero import stage_1_and_2

    current = getattr(stage_1_and_2, "count_used_parameters_in_backward", None)
    if not enabled:
        if isinstance(current, GraphTaskParameterCounter):
            stage_1_and_2.count_used_parameters_in_backward = current.original
        return False
    if isinstance(current, GraphTaskParameterCounter):
        return True
    if deepspeed.__version__ != "0.18.5":
        logger.warning("DeepSpeed parameter-count cache skipped for unverified version %s", deepspeed.__version__)
        return False
    if not callable(current):
        logger.warning("DeepSpeed parameter-count cache skipped: expected helper unavailable")
        return False
    engine = getattr(torch.autograd.Variable, "_execution_engine", None)
    if not hasattr(torch._C, "_current_graph_task_id") or not hasattr(engine, "queue_callback"):
        logger.warning("DeepSpeed parameter-count cache skipped: required autograd APIs unavailable")
        return False
    stage_1_and_2.count_used_parameters_in_backward = GraphTaskParameterCounter(current)
    logger.info("DeepSpeed 0.18.5: cache ZeRO used-parameter counts per autograd graph task")
    return True
