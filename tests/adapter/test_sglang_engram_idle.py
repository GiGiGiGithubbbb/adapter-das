import ast
import enum
import importlib.util
import os
from pathlib import Path
import sys
import types
from unittest.mock import Mock

import pytest
import torch

from hcu_adapter.bridges import sglang_engram_idle as bridge


def hasher():
    return types.SimpleNamespace(
        history=torch.full((4, 3), 17, dtype=torch.int32),
        primes=torch.empty((2, 3, 8), dtype=torch.int64),
        offsets=torch.empty((2, 24), dtype=torch.int64),
        max_ngram_size=4,
    )


@pytest.mark.parametrize("count", [0, 1, 6, 128])
def test_idle_masks_padding_without_accessing_request_slots(count):
    state = hasher()
    before = state.history.clone()
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_idle=lambda: True))
    original = Mock(side_effect=AssertionError("must not access request history"))
    output = bridge.around_forward(original, state, torch.arange(count), batch)
    assert output.shape == (count, 2, 24)
    assert output.dtype == torch.int64 and output.device.type == "cpu"
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.equal(state.history, before)
    original.assert_not_called()


def test_active_request_preserves_current_provider_and_exceptions():
    state, tokens = hasher(), torch.tensor([7, 11])
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_idle=lambda: False))
    result = object()
    original = Mock(return_value=result)
    assert bridge.around_forward(original, state, tokens, batch) is result
    original.assert_called_once_with(state, tokens, batch)
    original.side_effect = ValueError("active request failure")
    with pytest.raises(ValueError, match="active request failure"):
        bridge.around_forward(original, state, tokens, batch)


def test_uninitialized_history_is_still_rejected():
    state = hasher()
    state.history = None
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_idle=lambda: True))
    with pytest.raises(AssertionError, match="init_history"):
        bridge.around_forward(Mock(), state, torch.tensor([1]), batch)


def test_non_hip_install_does_not_import_host(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", None)
    bridge.install()


@pytest.fixture
def official(monkeypatch):
    selected = os.environ.get("HCU_TEST_SGLANG_TREE")
    if not selected:
        pytest.skip("set HCU_TEST_SGLANG_TREE to the official v0.5.22 tree")
    root = Path(selected) / "python/sglang/srt"
    namespace = {"torch": torch, "IntEnum": enum.IntEnum, "auto": enum.auto}
    nodes = []
    for relative, class_name, method in (
        ("model_executor/forward_batch_info.py", "ForwardMode", None),
        ("layers/engram.py", "EngramHasher", "forward"),
    ):
        tree = ast.parse((root / relative).read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
        nodes.append(cls if method is None else next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method))
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(root / "layers/engram.py"), "exec"), namespace)
    cls = type("EngramHasher", (), {"forward": namespace["forward"]})
    for name in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.plugins"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    engram = types.ModuleType("sglang.srt.layers.engram")
    engram.EngramHasher = cls
    monkeypatch.setitem(sys.modules, engram.__name__, engram)
    name = "sglang.srt.plugins.hook_registry"
    spec = importlib.util.spec_from_file_location(name, root / "plugins/hook_registry.py")
    hooks = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, hooks)
    spec.loader.exec_module(hooks)
    monkeypatch.setattr(torch.version, "hip", "test-only")
    register = Mock()
    monkeypatch.setattr(bridge.registry, "register", register)
    return cls, namespace["ForwardMode"], hooks.HookRegistry, register


def test_official_failure_then_registered_hook_and_repeated_install(official, monkeypatch):
    cls, modes, hooks, register = official
    state = cls()
    state.__dict__.update(vars(hasher()))
    batch = types.SimpleNamespace(forward_mode=modes.IDLE, req_pool_indices=torch.empty(0, dtype=torch.int64))
    tokens = torch.arange(6)
    with pytest.raises(AssertionError, match="not 4"):
        state.forward(tokens, batch)
    alias = types.ModuleType("engram_idle_test_alias")
    alias.forward = cls.forward
    monkeypatch.setitem(sys.modules, alias.__name__, alias)
    bridge.install()
    bridge.install()
    assert len(hooks._hooks[bridge.TARGET]) == 1
    register.assert_called_once()
    hooks.apply_hooks()
    assert bridge.TARGET in hooks._patched
    assert alias.forward is cls.forward
    before = state.history.clone()
    for count in (0, 3, 6, 17):
        result = alias.forward(state, torch.arange(count), batch)
        assert result.shape == (count, 2, 24)
        assert torch.count_nonzero(result) == 0
        assert torch.equal(state.history, before)
    bridge.install()
    assert len(hooks._hooks[bridge.TARGET]) == 1


def test_late_install_rejects_unapplied_hook(official):
    _, _, hooks, _ = official
    hooks._patched.add(bridge.TARGET)
    with pytest.raises(RuntimeError, match="before plugin hooks apply"):
        bridge.install()


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires HIP device")
def test_idle_graph_replay_does_not_modify_history():
    state = hasher()
    state.history = state.history.cuda()
    tokens = torch.arange(6, device="cuda")
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_idle=lambda: True))
    original = Mock(side_effect=AssertionError("unexpected original call"))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            bridge.around_forward(original, state, tokens, batch)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = bridge.around_forward(original, state, tokens, batch)
    for value in (13, 29, 71):
        tokens.fill_(value)
        state.history.fill_(value)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(output, torch.zeros_like(output))
        assert torch.equal(state.history, torch.full_like(state.history, value))
    original.assert_not_called()
