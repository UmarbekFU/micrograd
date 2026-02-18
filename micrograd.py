"""
micrograd.py  —  A scalar autograd engine.

Core idea:
  Every number is wrapped in a Value node.
  Every operation (+, *, tanh, …) builds a NEW Value node that remembers:
    - its numeric result  (data)
    - which nodes produced it  (_prev)
    - HOW to push gradients back to those nodes  (_backward)

  When you call .backward() on the loss, we:
    1. Topological-sort the entire graph (leaves first, root last → reversed).
    2. Walk in reverse: root → leaves, calling each node's _backward().
       Chain rule does the rest automatically.

No numpy.  No PyTorch.  Pure Python.
"""

import math


# ─────────────────────────────────────────────
#  Core engine
# ─────────────────────────────────────────────

class Value:
    """A single scalar value that tracks its gradient."""

    def __init__(self, data, _children=(), _op="", label=""):
        self.data = float(data)
        self.grad = 0.0          # dL/d(self) — accumulated during backward
        self.label = label       # optional human name for debugging

        # Internal bookkeeping for the computation graph
        self._prev = set(_children)
        self._op   = _op        # which op created this node (for printing)
        self._backward = lambda: None  # default: leaf node, nothing to propagate

    # ── forward operations ──────────────────────────────────────────────────

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # d(a+b)/da = 1,  d(a+b)/db = 1
            # chain rule: accumulate (don't overwrite — a node can be reused)
            self.grad  += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # d(a*b)/da = b,  d(a*b)/db = a
            self.grad  += other.data * out.grad
            other.grad += self.data  * out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        # exponent must be a plain number (int or float), not a Value
        assert isinstance(exponent, (int, float)), "exponent must be int/float"
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward():
            # d(x^n)/dx = n * x^(n-1)
            self.grad += exponent * (self.data ** (exponent - 1)) * out.grad

        out._backward = _backward
        return out

    def __neg__(self):           # -self
        return self * -1

    def __sub__(self, other):    # self - other
        return self + (-other)

    def __truediv__(self, other):  # self / other  →  self * other^-1
        return self * other ** -1

    # Right-hand versions so plain numbers work on the left side too
    def __radd__(self, other):   # other + self
        return self + other

    def __rmul__(self, other):   # other * self
        return self * other

    def __rsub__(self, other):   # other - self
        return Value(other) - self

    def __rtruediv__(self, other):  # other / self
        return Value(other) / self

    # ── activation / unary ops ──────────────────────────────────────────────

    def exp(self):
        x = self.data
        out = Value(math.exp(x), (self,), "exp")

        def _backward():
            # d(e^x)/dx = e^x  — which is exactly out.data
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self):
        assert self.data > 0, f"log of non-positive value {self.data}"
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            # d(ln x)/dx = 1/x
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        x = self.data
        t = math.tanh(x)           # (e^2x - 1) / (e^2x + 1)
        out = Value(t, (self,), "tanh")

        def _backward():
            # d(tanh x)/dx = 1 - tanh²x
            self.grad += (1.0 - t ** 2) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward():
            # d(relu x)/dx = 1 if x > 0 else 0
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        # σ(x) = 1 / (1 + e^-x)
        s = 1.0 / (1.0 + math.exp(-self.data))
        out = Value(s, (self,), "sigmoid")

        def _backward():
            # dσ/dx = σ(x) * (1 - σ(x))
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    def leaky_relu(self, alpha=0.01):
        x = self.data
        out = Value(x if x > 0 else alpha * x, (self,), "leaky_relu")

        def _backward():
            self.grad += (1.0 if x > 0 else alpha) * out.grad

        out._backward = _backward
        return out

    # ── backward pass ────────────────────────────────────────────────────────

    def backward(self):
        """Compute gradients for all nodes that contributed to self (the loss)."""

        # Step 1: topological sort — ensures every node is processed
        #         AFTER all nodes that depend on it.
        topo  = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # Step 2: seed the gradient of the output (dL/dL = 1)
        self.grad = 1.0

        # Step 3: walk in reverse topological order and call each _backward
        for node in reversed(topo):
            node._backward()

    # ── utilities ────────────────────────────────────────────────────────────

    def zero_grad(self):
        """Reset this node's gradient to 0."""
        self.grad = 0.0

    def __repr__(self):
        label = f" '{self.label}'" if self.label else ""
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f}{label})"


# ─────────────────────────────────────────────
#  Neural network building blocks
# ─────────────────────────────────────────────

import random

class Module:
    """Base class for all NN modules."""

    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    """
    One neuron: y = activation(w · x + b)

    activation: 'tanh' | 'relu' | 'sigmoid' | 'leaky_relu' | 'linear'
    """

    def __init__(self, n_inputs, activation="tanh"):
        # Weights initialised in [-1, 1]; bias = 0
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        assert len(x) == len(self.w), (
            f"Input size {len(x)} != weight count {len(self.w)}"
        )
        # dot product + bias
        raw = sum(wi * xi for wi, xi in zip(self.w, x)) + self.b

        act = self.activation
        if   act == "tanh":       return raw.tanh()
        elif act == "relu":       return raw.relu()
        elif act == "sigmoid":    return raw.sigmoid()
        elif act == "leaky_relu": return raw.leaky_relu()
        elif act == "linear":     return raw
        else:
            raise ValueError(f"Unknown activation '{act}'")

    def parameters(self):
        return self.w + [self.b]

    def __repr__(self):
        return f"Neuron(in={len(self.w)}, act={self.activation})"


class Layer(Module):
    """A fully-connected layer of n_out neurons, each receiving n_in inputs."""

    def __init__(self, n_in, n_out, activation="tanh"):
        self.neurons = [Neuron(n_in, activation) for _ in range(n_out)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        # If only one neuron, return scalar directly (nice for single-output nets)
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

    def __repr__(self):
        return f"Layer({self.neurons})"


class MLP(Module):
    """
    Multi-Layer Perceptron.

    layer_sizes: list of ints, e.g. [2, 4, 4, 1]
      means: 2 inputs → hidden layer of 4 → hidden layer of 4 → 1 output

    hidden_act / output_act: activation strings for hidden / output layers
    """

    def __init__(self, layer_sizes, hidden_act="tanh", output_act="linear"):
        layers = []
        for i in range(len(layer_sizes) - 1):
            is_output = (i == len(layer_sizes) - 2)
            act = output_act if is_output else hidden_act
            layers.append(Layer(layer_sizes[i], layer_sizes[i + 1], act))
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP({self.layers})"


# ─────────────────────────────────────────────
#  Loss functions
# ─────────────────────────────────────────────

def mse_loss(predictions, targets):
    """Mean Squared Error: (1/N) * Σ (y_pred - y_true)²"""
    assert len(predictions) == len(targets)
    n = len(predictions)
    loss = sum((p - t) ** 2 for p, t in zip(predictions, targets))
    return loss * (1.0 / n)


def binary_cross_entropy(predictions, targets):
    """
    BCE for binary classification (targets in {0, 1}, predictions in (0,1)).
    L = -(1/N) * Σ [ t*log(p) + (1-t)*log(1-p) ]
    """
    assert len(predictions) == len(targets)
    n = len(predictions)
    eps = 1e-7   # numerical stability
    loss = Value(0.0)
    for p, t in zip(predictions, targets):
        # clamp p to (eps, 1-eps) using a trick that stays differentiable
        # We build a plain-float clamped value, but keep gradient via p
        clamped = max(eps, min(1.0 - eps, p.data))
        # Use the formula but route gradient through original p
        loss = loss + (
            Value(-t) * p.log() + Value(-(1 - t)) * (Value(1.0) - p).log()
        )
    return loss * (1.0 / n)


def hinge_loss(predictions, targets):
    """
    SVM-style hinge loss. targets should be +1 or -1.
    L = (1/N) * Σ max(0, 1 - t*p)
    """
    assert len(predictions) == len(targets)
    n = len(predictions)
    loss = sum(
        (Value(1.0) - Value(t) * p).relu()
        for p, t in zip(predictions, targets)
    )
    return loss * (1.0 / n)


# ─────────────────────────────────────────────
#  Optimizer
# ─────────────────────────────────────────────

class SGD:
    """Vanilla stochastic gradient descent with optional momentum."""

    def __init__(self, params, lr=0.01, momentum=0.0):
        self.params   = params
        self.lr       = lr
        self.momentum = momentum
        self.velocity = [0.0] * len(params)

    def step(self):
        for i, p in enumerate(self.params):
            self.velocity[i] = self.momentum * self.velocity[i] - self.lr * p.grad
            p.data += self.velocity[i]

    def zero_grad(self):
        for p in self.params:
            p.grad = 0.0


# ─────────────────────────────────────────────
#  Demos
# ─────────────────────────────────────────────

def demo_gradient_check():
    """
    Manually verify gradients by tracing a small expression step by step.
    Expression: L = ((a * b) + c) * d  with a=2, b=-3, c=10, d=-2
    Expected: dL/da = b*d = 6,  dL/db = a*d = -4,  dL/dc = d = -2,  dL/dd = a*b+c = 4
    """
    print("=" * 50)
    print("DEMO 1: Gradient check on a tiny expression")
    print("=" * 50)

    a = Value(2.0,  label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")
    d = Value(-2.0, label="d")

    e = a * b          # -6
    f = e + c          #  4
    L = f * d          # -8

    L.backward()

    print(f"L = {L.data}")
    print(f"dL/da = {a.grad:.4f}  (expected  6.0)")
    print(f"dL/db = {b.grad:.4f}  (expected -4.0)")
    print(f"dL/dc = {c.grad:.4f}  (expected -2.0)")
    print(f"dL/dd = {d.grad:.4f}  (expected  4.0)")
    print()


def demo_neuron():
    """Forward + backward through a single neuron."""
    print("=" * 50)
    print("DEMO 2: Single neuron forward + backward")
    print("=" * 50)

    random.seed(0)
    n = Neuron(3, activation="tanh")
    x = [Value(1.0), Value(-2.0), Value(0.5)]
    y = n(x)

    print(f"Output: {y.data:.4f}")
    y.backward()
    print("Gradients on weights:", [f"{w.grad:.4f}" for w in n.w])
    print()


def demo_xor():
    """
    Train a small MLP to learn XOR — the simplest non-linearly-separable problem.
    XOR truth table:
      0, 0 → 0
      0, 1 → 1
      1, 0 → 1
      1, 1 → 0
    """
    print("=" * 50)
    print("DEMO 3: XOR — learning a non-linear boundary")
    print("=" * 50)

    random.seed(42)

    # Data
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y = [0.0,         1.0,         1.0,         0.0       ]

    # Model: 2 → 4 → 1
    model = MLP([2, 4, 1], hidden_act="tanh", output_act="sigmoid")
    optimizer = SGD(model.parameters(), lr=0.5)

    for epoch in range(500):
        preds = [model(xi) for xi in X]
        # sigmoid output → use BCE
        loss = mse_loss(preds, [Value(t) for t in y])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0 or epoch == 499:
            print(f"epoch {epoch:4d}  loss={loss.data:.6f}")

    print("\nFinal predictions:")
    for xi, target in zip(X, y):
        pred = model(xi)
        print(f"  {xi} → {pred.data:.4f}  (target {target})")
    print()


def demo_regression():
    """
    Fit a sine curve with an MLP.  Just a handful of points, enough to see it work.
    """
    print("=" * 50)
    print("DEMO 4: Regression — fitting sin(x)")
    print("=" * 50)

    random.seed(7)
    import math as _math

    # 8 training points in [0, π]
    X = [i * _math.pi / 7 for i in range(8)]
    y = [_math.sin(x) for x in X]

    model = MLP([1, 8, 8, 1], hidden_act="tanh", output_act="linear")
    optimizer = SGD(model.parameters(), lr=0.05, momentum=0.9)

    for epoch in range(1000):
        preds = [model([Value(xi)]) for xi in X]
        loss  = mse_loss(preds, [Value(t) for t in y])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0 or epoch == 999:
            print(f"epoch {epoch:4d}  MSE={loss.data:.6f}")

    print("\nPredictions vs targets:")
    for xi, t in zip(X, y):
        p = model([Value(xi)])
        print(f"  sin({xi:.3f}) = {t:.4f}   predicted {p.data:.4f}")
    print()


# ─────────────────────────────────────────────
#  Visualiser (ASCII computation graph)
# ─────────────────────────────────────────────

def print_graph(root, indent=0, visited=None):
    """
    Recursively print the computation graph from root → leaves.
    Useful for tiny graphs (big ones get unwieldy).
    """
    if visited is None:
        visited = set()
    if id(root) in visited:
        return
    visited.add(id(root))

    prefix = "  " * indent
    op_str = f"[{root._op}] " if root._op else ""
    lbl    = f"'{root.label}' " if root.label else ""
    print(f"{prefix}{op_str}{lbl}{root}")

    for child in root._prev:
        print_graph(child, indent + 1, visited)


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    demo_gradient_check()
    demo_neuron()
    demo_xor()
    demo_regression()
