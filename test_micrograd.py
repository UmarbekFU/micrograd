"""
test_micrograd.py  —  Numerical gradient checking.

The gold standard test for any autograd engine:
  For each parameter p, compare our analytical grad to a finite-difference estimate:
    ∂L/∂p  ≈  (L(p + h) - L(p - h)) / (2h)   for small h

If they agree to ~5 significant figures, the backward pass is correct.
"""

import math
import sys
sys.path.insert(0, ".")
from micrograd import Value

PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"


def numerical_grad(fn, val, h=1e-5):
    """Estimate ∂(fn)/∂val using central finite differences."""
    original = val.data

    val.data = original + h
    loss_plus = fn().data

    val.data = original - h
    loss_minus = fn().data

    val.data = original  # restore
    return (loss_plus - loss_minus) / (2 * h)


def check(name, analytical, numerical, tol=1e-5):
    err = abs(analytical - numerical)
    ok  = err < tol
    status = PASS if ok else FAIL
    print(f"  [{name}]{status}  analytical={analytical:.8f}  numerical={numerical:.8f}  err={err:.2e}")
    return ok


def test_basic_ops():
    print("\n── Basic ops ──────────────────────────────────────────")
    all_ok = True

    a = Value(2.0)
    b = Value(3.0)

    tests = {
        "add  a":    (lambda: a + b,         a),
        "add  b":    (lambda: a + b,         b),
        "mul  a":    (lambda: a * b,         a),
        "mul  b":    (lambda: a * b,         b),
        "pow  a^3":  (lambda: a ** 3,        a),
        "sub  a":    (lambda: a - b,         a),
        "div  a":    (lambda: a / b,         a),
        "div  b":    (lambda: a / b,         b),
        "neg  a":    (lambda: -a,            a),
    }

    for name, (fn_factory, param) in tests.items():
        # Reset, run forward + backward
        a.grad = 0.0; b.grad = 0.0
        loss = fn_factory()
        loss.backward()
        analytical = param.grad
        numerical  = numerical_grad(fn_factory, param)
        all_ok &= check(name, analytical, numerical)

    return all_ok


def test_activations():
    print("\n── Activation functions ───────────────────────────────")
    all_ok = True

    x = Value(0.7)

    activations = {
        "tanh":       lambda: x.tanh(),
        "relu(+)":    lambda: x.relu(),
        "sigmoid":    lambda: x.sigmoid(),
        "exp":        lambda: x.exp(),
        "log":        lambda: x.log(),
        "leaky_relu": lambda: x.leaky_relu(alpha=0.01),
    }

    # Also test relu on a negative value
    xneg = Value(-0.5)
    activations["relu(-)"] = lambda: xneg.relu()

    for name, fn in activations.items():
        param = xneg if name == "relu(-)" else x
        param.grad = 0.0
        loss = fn()
        loss.backward()
        analytical = param.grad
        numerical  = numerical_grad(fn, param)
        all_ok &= check(name, analytical, numerical)

    return all_ok


def test_chain_rule():
    print("\n── Chain rule / composed expressions ──────────────────")
    all_ok = True

    a = Value(1.5)
    b = Value(-0.5)

    def fn1(): return (a * b + a.tanh()) ** 2

    a.grad = 0.0; b.grad = 0.0
    fn1().backward()
    all_ok &= check("(a*b + tanh(a))²  ∂/∂a", a.grad, numerical_grad(fn1, a))
    all_ok &= check("(a*b + tanh(a))²  ∂/∂b", b.grad, numerical_grad(fn1, b))

    # a node used multiple times (tests gradient accumulation)
    def fn2(): return a * a + a   # ∂/∂a = 2a + 1 = 4.0

    a.grad = 0.0
    fn2().backward()
    all_ok &= check("a*a + a  ∂/∂a (reuse)", a.grad, numerical_grad(fn2, a))

    # deeper chain
    def fn3(): return ((a.exp()).log()).tanh()   # should be ~ tanh(a)

    a.grad = 0.0
    fn3().backward()
    all_ok &= check("tanh(log(exp(a)))  ∂/∂a", a.grad, numerical_grad(fn3, a))

    return all_ok


def test_mlp_gradients():
    print("\n── MLP gradient check ─────────────────────────────────")
    import random
    from micrograd import MLP, Value
    random.seed(0)

    model = MLP([3, 4, 1], hidden_act="tanh", output_act="linear")
    x_in  = [Value(0.5), Value(-1.0), Value(0.3)]
    target = Value(1.0)

    all_ok = True

    # Check gradient on a sample of parameters
    params = model.parameters()
    sample = params[:4] + params[-4:]   # first 4 and last 4

    for i, p in enumerate(sample):
        def fn():
            model.zero_grad()
            out  = model(x_in)
            if isinstance(out, list):
                out = out[0]
            loss = (out - target) ** 2
            return loss

        p.grad = 0.0
        loss = fn()
        loss.backward()
        analytical = p.grad
        numerical  = numerical_grad(fn, p)
        all_ok &= check(f"param[{i}]", analytical, numerical)

    return all_ok


if __name__ == "__main__":
    results = [
        test_basic_ops(),
        test_activations(),
        test_chain_rule(),
        test_mlp_gradients(),
    ]
    print()
    if all(results):
        print("All tests passed.")
    else:
        print("Some tests FAILED.")
        sys.exit(1)
