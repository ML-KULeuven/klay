"""
Test for numerical stability issues in backward pass with log probabilities.

This test identifies cases where forward pass produces finite values but
backward pass introduces NaNs, particularly when inputs are close to -inf
or when log probabilities approach 0 (probability = 1).
"""
import pytest

pytest.importorskip("torch")

import torch

import klay
from klay.torch.utils import CUTOFF, log1mexp


def _and_circuit():
    """ a and b """
    c = klay.Circuit()
    c.set_root(c.and_node([c.literal_node(1), c.literal_node(2)]))
    return c


def _or_circuit():
    """ a or b, as the d-DNNF a or (not a and b) """
    c = klay.Circuit()
    a, not_a, b = c.literal_node(1), c.literal_node(-1), c.literal_node(2)
    c.set_root(c.or_node([a, c.and_node([not_a, b])]))
    return c


def _circuit_grad(circuit, probs, eps):
    module = circuit.to_torch_module(semiring="log", eps=eps, compile=False)
    x = torch.tensor(probs).log().requires_grad_()
    module(x).sum().backward()
    return x.grad


def test_log1mexp_gradient_stability():
    test_cases = [-1e-10, -0.01, -0.1, -1.0, -10.0, -100.0, -1000.0]

    for x in test_cases:
        x = torch.tensor(x, dtype=torch.float32).requires_grad_(True)
        out = log1mexp(x)

        assert torch.isfinite(out), f"Output is not finite for {x}."
        out.backward()
        assert torch.isfinite(x.grad), f"Gradient is not finite for {x}."


@pytest.mark.parametrize("eps", [0, 1e-12])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log1mexp_gradient_at_cutoff(dtype, eps):
    """ Regression test for issue #35: zero gradient at exactly log(0.5). """
    x = torch.tensor(CUTOFF, dtype=dtype, requires_grad=True)
    log1mexp(x, eps).backward()
    assert x.grad.item() == pytest.approx(-1.)


def test_log1mexp_at_zero():
    x = torch.tensor(0., requires_grad=True)
    out = log1mexp(x, eps=0)
    out.backward()
    assert out == float('-inf')
    assert x.grad == 0


def test_log1mexp_invalid_inputs_stay_nan():
    assert log1mexp(torch.tensor([0.5, float('nan')]), eps=0).isnan().all()


@pytest.mark.parametrize("eps", [0, 1e-12])
def test_circuit_gradient_at_half(eps):
    """ Regression test for issue #35. """
    grad = _circuit_grad(_or_circuit(), [0.5, 0.5], eps)
    assert torch.allclose(grad, torch.tensor([1 / 3, 1 / 3]))


@pytest.mark.parametrize("eps", [0, 1e-12])
def test_circuit_gradient_at_one_unused_negation(eps):
    """ Regression test for issue #36: nan gradient at log-probability 0. """
    grad = _circuit_grad(_and_circuit(), [1., 0.3], eps)
    assert torch.allclose(grad, torch.tensor([1., 1.]))


def test_circuit_gradient_at_one_used_negation():
    """ The eps of the module reaches the negation, which gives the exact gradient. """
    grad = _circuit_grad(_or_circuit(), [1., 0.3], eps=1e-12)
    assert torch.allclose(grad, torch.tensor([0.7, 0.]), atol=1e-5)
    grad = _circuit_grad(_or_circuit(), [1., 0.3], eps=0)
    assert torch.isfinite(grad).all()


def test_to_pc_keeps_eps():
    module = _or_circuit().to_torch_module(semiring="log", eps=1e-12, compile=False)
    pc = module.to_pc(torch.tensor([0.4, 0.3]).log())
    assert pc._eps == 1e-12


if __name__ == "__main__":
    test_log1mexp_gradient_stability()
