"""Parity tests for the CUDA backend (TorchBriscola) vs the CPU Rust engine.

Run with a CUDA-enabled torch environment, e.g.::

    .venv311/bin/python -m pytest tests/test_cuda.py -q

Skipped automatically when torch is missing or CUDA is unavailable.
"""

from __future__ import annotations

import numpy as np
import pytest

from briscola_vec import VecBriscola

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA device not available", allow_module_level=True)

from briscola_vec.cuda_env import TorchBriscola  # noqa: E402

FIELDS = ("obs", "mask", "next_seat", "done", "rewards", "points", "trick_winner")


def _np(t) -> np.ndarray:
    return t.detach().cpu().numpy()


def _assert_step_equal(sc, sg, label: str = "") -> None:
    for name in FIELDS:
        a = getattr(sc, name)
        b = _np(getattr(sg, name))
        if name == "points":
            b = b.astype(np.uint16)
        assert a.dtype == b.dtype, f"{label}/{name}: dtype {a.dtype} vs {b.dtype}"
        assert a.shape == b.shape, f"{label}/{name}: shape {a.shape} vs {b.shape}"
        if not np.array_equal(a, b):
            idx = np.argwhere(a != b)[:5]
            raise AssertionError(f"{label}/{name} differs at {idx.tolist()}")


def _assert_full_state_equal(cpu, gpu, label: str = "") -> None:
    fc = cpu.full_state()
    fg = gpu.full_state()
    assert set(fc.keys()) == set(fg.keys())
    for k in fc:
        assert fc[k].dtype == fg[k].dtype, f"{label}/{k}: {fc[k].dtype} vs {fg[k].dtype}"
        if not np.array_equal(fc[k], fg[k]):
            idx = np.argwhere(fc[k] != fg[k])[:5]
            raise AssertionError(f"{label}/full_state[{k}] differs at {idx.tolist()}")


def _random_actions(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scores = rng.random(mask.shape)
    scores[~mask] = -1.0
    return scores.argmax(axis=1).astype(np.int64)


def test_reset_contract_and_parity():
    n = 8
    vec = VecBriscola(n, seed=7, reward="win", auto_reset=True)
    gpu = TorchBriscola(n, seed=7, reward="win", auto_reset=True)
    assert gpu.num_envs == n and gpu.obs_dim == 171 and gpu.obs_version == 1
    assert gpu.seed == 7 and gpu.reward == "win" and gpu.auto_reset is True
    sc = vec.reset()
    sg = gpu.reset()
    assert isinstance(sg.obs, torch.Tensor) and sg.obs.is_cuda
    assert sg.obs.shape == (n, 171) and sg.obs.dtype == torch.float32
    assert sg.mask.shape == (n, 40) and sg.mask.dtype == torch.bool
    assert sg.next_seat.dtype == torch.uint8 and sg.done.dtype == torch.bool
    assert sg.rewards.dtype == torch.float32 and sg.points.dtype == torch.int16
    assert sg.trick_winner.dtype == torch.uint8
    assert sg.seat is sg.next_seat
    _assert_step_equal(sc, sg, "reset")
    _assert_full_state_equal(vec, gpu, "reset")


@pytest.mark.parametrize("reward", ["win", "margin", "trick_points", "trick_margin"])
@pytest.mark.parametrize("auto_reset", [True, False])
def test_random_trajectories_match_cpu(reward, auto_reset):
    n = 12
    steps = 160 if auto_reset else 39
    vec = VecBriscola(n, seed=123, reward=reward, auto_reset=auto_reset)
    gpu = TorchBriscola(n, seed=123, reward=reward, auto_reset=auto_reset, debug=True)
    sc = vec.reset()
    sg = gpu.reset()
    _assert_step_equal(sc, sg, "reset")
    rng = np.random.default_rng(2024)
    for t in range(steps):
        actions = _random_actions(sc.mask, rng)
        sc = vec.step(actions)
        sg = gpu.step(torch.from_numpy(actions).cuda())
        _assert_step_equal(sc, sg, f"{reward}/{auto_reset}/t{t}")
        if t % 7 == 0 or t == steps - 1:
            _assert_full_state_equal(vec, gpu, f"{reward}/{auto_reset}/t{t}")


def test_explicit_seeds_and_reset_parity():
    n = 5
    seeds = [11, 12, 2**63 + 5, 2**64 - 1, 0]
    vec = VecBriscola(n, seed=1)
    gpu = TorchBriscola(n, seed=1)
    sc = vec.reset(seeds)
    sg = gpu.reset(seeds)
    _assert_step_equal(sc, sg, "reset/seeds")
    _assert_full_state_equal(vec, gpu, "reset/seeds")

    rng = np.random.default_rng(0)
    for t in range(45):
        a = _random_actions(sc.mask, rng)
        sc = vec.step(a)
        sg = gpu.step(torch.from_numpy(a).cuda())
    _assert_step_equal(sc, sg, "after seeds play")

    # reset() without seeds goes back to the constructor seed, matching CPU
    vec2 = VecBriscola(n, seed=1)
    gpu2 = TorchBriscola(n, seed=1)
    _assert_step_equal(vec2.reset(), gpu2.reset(), "reset default")

    with pytest.raises(ValueError):
        gpu.reset([1, 2])
    with pytest.raises(ValueError):
        gpu.reset([1, -2, 3, 4, 5])
    with pytest.raises(ValueError):
        gpu.reset("abcde")


def test_constructor_validation():
    for bad in (0, -1, True, 1.5, "4"):
        with pytest.raises(ValueError):
            TorchBriscola(bad)
    with pytest.raises(ValueError):
        TorchBriscola(2, seed=-1)
    with pytest.raises(ValueError):
        TorchBriscola(2, seed=1 << 64)
    with pytest.raises(ValueError):
        TorchBriscola(2, seed=True)
    with pytest.raises(ValueError):
        TorchBriscola(2, reward="points")
    with pytest.raises(ValueError):
        TorchBriscola(2, device="cpu")


def test_greedy_and_privileged_match_cpu():
    n = 16
    vec = VecBriscola(n, seed=99)
    gpu = TorchBriscola(n, seed=99)
    sc = vec.reset()
    sg = gpu.reset()
    rng = np.random.default_rng(5)
    for t in range(25):
        assert np.array_equal(vec.greedy_actions(), _np(gpu.greedy_actions()))
        pc = vec.privileged()
        pg = gpu.privileged()
        for k in pc:
            assert np.array_equal(pc[k], _np(pg[k])), f"{k} at t={t}"
        a = _random_actions(sc.mask, rng)
        sc = vec.step(a)
        sg = gpu.step(torch.from_numpy(a).cuda())


def test_debug_errors_match_cpu_and_do_not_mutate():
    n = 4
    vec = VecBriscola(n, seed=3, auto_reset=False)
    gpu = TorchBriscola(n, seed=3, auto_reset=False, debug=True)
    vec.reset()
    gpu.reset()
    before = gpu.full_state()
    for bad in ([99, 0, 0, 0], [-1, 0, 0, 0]):
        with pytest.raises(ValueError) as ei:
            gpu.step(torch.tensor(bad, device="cuda", dtype=torch.int64))
        assert "0..39" in str(ei.value)
    # card not in hand: pick a card not in slot 0's hand
    mask0 = gpu.observe()[1][0].cpu().numpy()
    bad_card = int(np.flatnonzero(~mask0)[0])
    with pytest.raises(ValueError) as ei:
        gpu.step(torch.tensor([bad_card, 0, 0, 0], device="cuda", dtype=torch.int64))
    assert "not in the acting seat's hand" in str(ei.value)
    after = gpu.full_state()
    for k in before:
        assert np.array_equal(before[k], after[k]), f"mutated on error: {k}"

    # stepped finished slot with auto_reset=False
    step = gpu.reset()
    rng = np.random.default_rng(0)
    for _ in range(40):
        m = _np(step.mask)
        a = torch.from_numpy(_random_actions(m, rng)).cuda()
        step = gpu.step(a)
    with pytest.raises(ValueError) as ei:
        gpu.step(a)
    assert "game is over and auto_reset=False" in str(ei.value)


def test_step_action_input_validation_and_dtypes():
    gpu = TorchBriscola(4, seed=0)
    step = gpu.reset()
    good = torch.from_numpy(step.mask.cpu().numpy().argmax(axis=1).astype(np.int64)).cuda()
    torch.cuda.synchronize()
    for label, action, msg in [
        ("shape", good[:3], "shape (4,)"),
        ("float", good.to(torch.float32), "integer"),
        ("2d", good.view(1, 4), "shape (4,)"),
    ]:
        with pytest.raises(ValueError) as ei:
            gpu.step(action)
        assert msg in str(ei.value), (label, str(ei.value))
    # int32 CUDA tensors are accepted (cast on device)
    gpu.step(good.to(torch.int32))
    # Numpy arrays are accepted (copied to device)
    gpu.step(good.cpu().numpy())


def test_determinism_and_slot_independence():
    n = 8
    a = TorchBriscola(n, seed=42, debug=True)
    b = TorchBriscola(n, seed=42, debug=True)
    c = TorchBriscola(n + 8, seed=42, debug=True)
    sa, sb, sc = a.reset(), b.reset(), c.reset()
    rng = np.random.default_rng(1)
    for t in range(60):
        acts = _random_actions(_np(sa.mask), rng).astype(np.int64)
        full = np.concatenate([acts, _random_actions(_np(sc.mask)[n:], rng).astype(np.int64)])
        sa = a.step(torch.from_numpy(acts).cuda())
        sb = b.step(torch.from_numpy(acts).cuda())
        sc = c.step(torch.from_numpy(full).cuda())
        for f in FIELDS:
            va = getattr(sa, f)
            vb = getattr(sb, f)
            vc = getattr(sc, f)[:n]
            assert torch.equal(va, vb), f
            assert torch.equal(va, vc), f"{f} differs when other slots differ (t={t})"


def test_observe_matches_cpu_without_stepping():
    n = 6
    vec = VecBriscola(n, seed=8)
    gpu = TorchBriscola(n, seed=8)
    step_c = vec.reset()
    step_g = gpu.reset()
    rng = np.random.default_rng(3)
    for t in range(10):
        a = _random_actions(step_c.mask, rng)
        step_c = vec.step(a)
        step_g = gpu.step(torch.from_numpy(a).cuda())
    oc, mc, nc = vec.observe()
    og, mg, ng = gpu.observe()
    assert np.array_equal(oc, _np(og))
    assert np.array_equal(mc, _np(mg))
    assert np.array_equal(nc, _np(ng))
