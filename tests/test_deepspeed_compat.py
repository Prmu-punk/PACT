"""Compare real autograd reachability counts, including checkpoint subgraphs."""

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from openwam.train.utils.deepspeed_compat import GraphTaskParameterCounter, set_deepspeed_parameter_count_cache

deepspeed = pytest.importorskip("deepspeed")
from deepspeed.runtime.utils import count_used_parameters_in_backward


@pytest.mark.parametrize("reentrant", [None, False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_counts_and_gradients_match_with_dynamic_unused_parameters(reentrant, nested):
    def run(cached):
        torch.manual_seed(92)
        layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(5)])
        params = list(layers.parameters())
        # Include a duplicated parameter and a frozen tensor in the scanned list.
        scanned = params + [params[0], nn.Parameter(torch.ones(4), requires_grad=False)]
        calls = []

        def original(p):
            calls.append(torch._C._current_graph_task_id())
            return count_used_parameters_in_backward(p)

        counter = GraphTaskParameterCounter(original) if cached else original
        traces = []
        for idx, parameter in enumerate(params):
            parameter.register_post_accumulate_grad_hook(
                lambda p, idx=idx: traces.append((idx, counter(scanned))))
        results = []
        for branch in (2, 3, 2):  # Layer 4 is always unused; other unused parameters change.
            layers.zero_grad(set_to_none=True)
            x = torch.randn(3, 4, requires_grad=True)

            def inner(value):
                return layers[1](value).tanh()

            def block(value):
                return checkpoint(inner, value, use_reentrant=reentrant) if nested and reentrant is not None else inner(value)

            y = layers[0](x)
            y = checkpoint(block, y, use_reentrant=reentrant) if reentrant is not None else block(y)
            loss = layers[branch](y).square().sum()
            loss.backward()
            results.append((loss.detach(), x.grad.clone(),
                            [None if p.grad is None else p.grad.clone() for p in params]))
        return results, traces, calls, counter

    expected, trace_expected, calls_expected, _ = run(False)
    actual, trace_actual, calls_actual, counter = run(True)
    assert trace_actual == trace_expected
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert len(calls_actual) < len(calls_expected)
    assert len(calls_actual) == len(set(calls_actual))
    assert not counter._local.cache


def test_retained_graph_and_partial_backward_get_fresh_counts():
    params = [nn.Parameter(torch.tensor(float(i + 1))) for i in range(4)]
    seen, calls = [], []

    def original(p):
        calls.append(torch._C._current_graph_task_id())
        return count_used_parameters_in_backward(p)

    counter = GraphTaskParameterCounter(original)
    for p in params:
        p.register_post_accumulate_grad_hook(lambda _: seen.append(counter(params)))
    loss = sum(p.square() for p in params)
    loss.backward(inputs=params[:2], retain_graph=True)
    assert seen == [2, 2]
    assert [p.grad for p in params[2:]] == [None, None]
    seen.clear()
    loss.backward()
    assert seen == [4] * 4
    assert len(calls) == 2 and calls[0] != calls[1]
    assert not counter._local.cache


def test_separate_parameter_lists_in_same_backward():
    p, q, unused = [nn.Parameter(torch.ones(())) for _ in range(3)]
    a, b = [p, q, unused], [unused]
    counter = GraphTaskParameterCounter(count_used_parameters_in_backward)
    seen = []
    for value in (p, q):
        value.register_post_accumulate_grad_hook(lambda _: seen.append((counter(a), counter(b))))
    (p + q).backward()
    assert seen == [(2, 0), (2, 0)]
    assert not counter._local.cache


def test_outside_backward_keeps_original_error():
    counter = GraphTaskParameterCounter(count_used_parameters_in_backward)
    with pytest.raises(RuntimeError, match="during backward"):
        counter([nn.Parameter(torch.ones(()))])


def test_install_is_version_guarded_reversible_and_idempotent(monkeypatch):
    from deepspeed.runtime.zero import stage_1_and_2 as module

    monkeypatch.setattr(module, "count_used_parameters_in_backward", count_used_parameters_in_backward)
    monkeypatch.setattr(deepspeed, "__version__", "unverified")
    assert not set_deepspeed_parameter_count_cache(True)
    assert module.count_used_parameters_in_backward is count_used_parameters_in_backward
    monkeypatch.setattr(deepspeed, "__version__", "0.18.5")
    assert set_deepspeed_parameter_count_cache(True)
    installed = module.count_used_parameters_in_backward
    assert set_deepspeed_parameter_count_cache(True)
    assert module.count_used_parameters_in_backward is installed
    assert not set_deepspeed_parameter_count_cache(False)
    assert module.count_used_parameters_in_backward is count_used_parameters_in_backward
