# ruff: noqa: T201
"""Prototype quadrature strategies for GenericDist normalization with cusps.

This is a standalone experiment for scipp-atlas/pyhs3 issue #510. It does not
change the library. Run from the repository root:

    python prototypes/generic_dist_cusps.py

The script compares several strategies on the issue reproducer

    1 + 0.1*abs(x) + sin(sqrt(abs(x*alpha + 0.1)))

and on a few related expressions. The reference integral is computed with
``scipy.integrate.quad`` after splitting at the known kinks.

Strategies
----------
current
    The existing 64-point Gauss-Legendre rule over the whole domain.
composite_gl
    Uniform panels with Gauss-Legendre on each panel, without symbolic analysis.
split_gl
    Split at symbolic kink points found with SymPy, then ordinary Gauss-Legendre
    on each piece.
split_mapped_gl
    Split at symbolic kink points, then apply an endpoint-clustering map on
    each piece (quadratic at one kink endpoint, sin^2 at two) and use
    Gauss-Legendre. This removes the square-root cusp at the endpoint.
split_tanh_sinh
    Split at symbolic kink points, then use tanh-sinh (double-exponential)
    quadrature on each piece.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import pytensor.tensor as pt
import sympy as sp
from pytensor import function
from scipy.integrate import IntegrationWarning, quad

from pyhs3.context import Context
from pyhs3.distributions.mathematical import GenericDist
from pyhs3.generic_parse import parse_expression, sympy_to_pytensor
from pyhs3.normalization import substitute_variable

MAX_BREAKPOINTS = 16


@dataclass
class Problem:
    """A compiled GenericDist expression on a symbolic observable domain."""

    expression: str
    x_name: str
    domain: tuple[float, float]
    parameter_values: dict[str, float]
    sympy_expr: sp.Expr
    param_names: tuple[str, ...]
    x_leaf: Any
    param_vars: dict[str, Any]
    context: Context
    raw: Any
    raw_fn: Any

    @property
    def inputs(self) -> list[Any]:
        """Function inputs: the observable leaf followed by the parameters."""
        return [self.x_leaf, *(self.param_vars[name] for name in self.param_names)]

    def argument_values(self, values: dict[str, float] | None = None) -> list[Any]:
        """Runtime values for :attr:`inputs` (the observable is unused)."""
        vals = self.parameter_values if values is None else values
        return [np.array([0.0], dtype=np.float64)] + [
            float(vals[name]) for name in self.param_names
        ]

    def compile(self, expression: Any) -> Any:
        """Compile an expression as a function of the problem's inputs."""
        return function(
            self.inputs,
            expression,
            mode="FAST_COMPILE",
            on_unused_input="ignore",
        )

    def evaluate(
        self, expression: Any, values: dict[str, float] | None = None
    ) -> float:
        """Compile and evaluate a scalar or length-one expression."""
        fn = self.compile(expression)
        result = fn(*self.argument_values(values))
        return float(np.asarray(result).reshape(-1)[0])


def make_problem(
    expression: str,
    *,
    x_name: str = "x",
    domain: tuple[float, float],
    parameter_values: dict[str, float] | None = None,
) -> Problem:
    """Build a GenericDist and its raw likelihood for *expression*."""
    param_values = dict(parameter_values or {})
    sympy_expr = parse_expression(expression)
    literal_names = {d.name for d in sympy_expr.atoms(sp.Dummy)}
    free_names = {
        symbol.name
        for symbol in sympy_expr.free_symbols
        if symbol.name != x_name
        and symbol.name not in literal_names
        and not isinstance(symbol, sp.Dummy)
    }
    if free_names != set(param_values):
        msg = (
            f"Expression has parameters {sorted(free_names)} but values were "
            f"given for {sorted(param_values)}"
        )
        raise ValueError(msg)
    param_names = tuple(sorted(free_names))
    x_leaf = pt.vector(x_name)
    param_vars = {name: pt.scalar(name) for name in param_names}
    context = Context(
        parameters={x_name: x_leaf, **param_vars},
        observables={
            x_name: (
                pt.constant(domain[0], dtype="float64"),
                pt.constant(domain[1], dtype="float64"),
            )
        },
    )
    dist = GenericDist(name="prototype", expression=expression)
    raw = dist.likelihood(context)
    inputs = [x_leaf, *(param_vars[name] for name in param_names)]
    raw_fn = function(
        inputs,
        raw,
        mode="FAST_COMPILE",
        on_unused_input="ignore",
    )
    return Problem(
        expression=expression,
        x_name=x_name,
        domain=domain,
        parameter_values=param_values,
        sympy_expr=sympy_expr,
        param_names=param_names,
        x_leaf=x_leaf,
        param_vars=param_vars,
        context=context,
        raw=raw,
        raw_fn=raw_fn,
    )


def _numeric_sympy(problem: Problem) -> sp.Expr:
    """Replace HS3 numeric literals (SymPy Dummies) by real numbers."""
    return problem.sympy_expr.xreplace(
        {dummy: sp.sympify(dummy.name) for dummy in problem.sympy_expr.atoms(sp.Dummy)}
    )


def _solve_zero(expression: sp.Expr, x_symbol: sp.Symbol) -> list[sp.Expr]:
    """Return real finite solutions of expression == 0 for x_symbol."""
    if x_symbol not in expression.free_symbols:
        return []
    solutions: list[sp.Expr] = []
    try:
        solved = sp.solve(expression, x_symbol)
        if isinstance(solved, list):
            solutions = solved
    except Exception:  # noqa: BLE001 - SymPy can fail with many exception types
        solutions = []
    if not solutions:
        try:
            solved_set = sp.solveset(expression, x_symbol, domain=sp.S.Reals)
            if isinstance(solved_set, sp.FiniteSet):
                solutions = list(solved_set)
        except Exception:  # noqa: BLE001
            solutions = []
    roots: list[sp.Expr] = []
    for solution in solutions:
        if not isinstance(solution, sp.Expr):
            continue
        if x_symbol in solution.free_symbols:
            continue
        if solution.has(sp.I, sp.nan, sp.oo, -sp.oo, sp.zoo):
            continue
        roots.append(solution)
    return roots


def find_kink_roots(problem: Problem) -> list[sp.Expr]:
    """Find symbolic kink/singularity points of *problem*'s expression.

    Numeric literals are substituted before solving: the parser stores them as
    SymPy Dummies (``_0.1``, ``_1``), and ``solve`` does not know their values.
    """
    numeric = _numeric_sympy(problem)
    x_symbol = sp.Symbol(problem.x_name)

    def zeros(expression: sp.Expr) -> list[sp.Expr]:
        name = getattr(expression.func, "__name__", "")
        if name in ("abs", "sqrt", "pow"):
            return zeros(expression.args[0])
        if expression.is_Mul:
            found: list[sp.Expr] = []
            for factor in expression.args:
                if x_symbol in factor.free_symbols:
                    found.extend(zeros(factor))
            return found
        return _solve_zero(expression, x_symbol)

    roots: list[sp.Expr] = []
    seen: set[str] = set()

    def add(root: sp.Expr) -> None:
        key = str(root)
        if key not in seen:
            seen.add(key)
            roots.append(root)

    for fn in numeric.atoms(sp.Function):
        name = fn.func.__name__
        candidates: list[sp.Expr] = []
        if name in ("abs", "sqrt") or (name == "pow" and not fn.args[1].is_Integer):
            candidates = zeros(fn.args[0])
        elif name in ("min", "max"):
            candidates = _solve_zero(fn.args[0] - fn.args[1], x_symbol)
        for root in candidates:
            add(root)
            if len(roots) >= MAX_BREAKPOINTS:
                return roots
    return roots


def roots_to_pytensor(problem: Problem, roots: list[sp.Expr]) -> list[Any]:
    """Convert SymPy roots into symbolic PyTensor scalars."""
    converted: list[Any] = []
    for root in roots:
        free_names = sorted(
            {
                symbol.name
                for symbol in root.free_symbols
                if not isinstance(symbol, sp.Dummy)
            }
        )
        missing = [name for name in free_names if name not in problem.param_vars]
        if missing:
            msg = f"Kink root {root} uses unknown parameters {missing}"
            raise ValueError(msg)
        if not free_names:
            converted.append(pt.constant(float(root), dtype="float64"))
        else:
            converted.append(
                sympy_to_pytensor(
                    root, [problem.param_vars[name] for name in free_names]
                )
            )
    return converted


def _sorted_clipped_points(points: list[Any], lower: Any, upper: Any) -> list[Any]:
    """Clip breakpoints to the domain and sort them with a min/max network."""
    if not points:
        return []
    values = [pt.clip(point, lower, upper) for point in points]
    # Bubble-sort compare-exchange network; every comparator is min/max, so the
    # ordering works symbolically even when roots depend on parameters.
    count = len(values)
    for end in range(count - 1, 0, -1):
        for index in range(end):
            low = pt.minimum(values[index], values[index + 1])
            high = pt.maximum(values[index], values[index + 1])
            values[index], values[index + 1] = low, high
    return values


@cache
def _gl_rule(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(n)


@cache
def _tanh_sinh_rule(n: int, truncation: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(-truncation, truncation, n)
    u = (np.pi / 2.0) * np.sinh(t)
    x = np.tanh(u)
    dx_dt = (np.pi / 2.0) * np.cosh(t) * (1.0 - x * x)
    h = t[1] - t[0]
    return x, dx_dt * h


def _sum_terms(terms: list[Any]) -> Any:
    """Balanced sum of symbolic terms (keeps binary graphs shallow)."""
    if len(terms) == 1:
        return terms[0]
    midpoint = len(terms) // 2
    return _sum_terms(terms[:midpoint]) + _sum_terms(terms[midpoint:])


def _integrate_piece(
    problem: Problem,
    lower: Any,
    upper: Any,
    *,
    kind: str,
    n: int,
    left_breakpoint: bool = False,
    right_breakpoint: bool = False,
    truncation: float = 3.0,
) -> Any:
    """Return one symbolic integral over [lower, upper]."""
    if kind == "tanh_sinh":
        unit_nodes, unit_weights = _tanh_sinh_rule(n, truncation)
        nodes = pt.constant(unit_nodes)
        weights = pt.constant(unit_weights)
        half = (upper - lower) / 2.0
        midpoint = (upper + lower) / 2.0
        x_points = half * nodes + midpoint
        piece_weights = half * weights
    elif kind == "gl":
        unit_nodes, unit_weights = _gl_rule(n)
        nodes = pt.constant(unit_nodes)
        weights = pt.constant(unit_weights)
        half = (upper - lower) / 2.0
        midpoint = (upper + lower) / 2.0
        x_points = half * nodes + midpoint
        piece_weights = half * weights
    elif kind == "mapped_gl":
        unit_nodes, unit_weights = _gl_rule(n)
        nodes = pt.constant(unit_nodes)
        weights = pt.constant(unit_weights)
        if not left_breakpoint and not right_breakpoint:
            half = (upper - lower) / 2.0
            midpoint = (upper + lower) / 2.0
            x_points = half * nodes + midpoint
            piece_weights = half * weights
        else:
            s = (nodes + 1.0) / 2.0
            half_weights = weights / 2.0
            width = upper - lower
            if left_breakpoint and right_breakpoint:
                x_points = lower + width * pt.sin(np.pi * s / 2.0) ** 2
                jacobian = width * (np.pi / 2.0) * pt.sin(np.pi * s)
                piece_weights = half_weights * jacobian
            elif left_breakpoint:
                x_points = lower + width * s * s
                jacobian = 2.0 * width * s
                piece_weights = half_weights * jacobian
            else:
                x_points = upper - width * s * s
                jacobian = 2.0 * width * s
                piece_weights = half_weights * jacobian
        # The substitution is done at the observable leaf; all other nodes are
        # rebuilt by make_node so their inferred types stay consistent.
    else:  # pragma: no cover - programming error
        msg = f"Unknown quadrature kind: {kind}"
        raise ValueError(msg)

    integrand = substitute_variable(problem.raw, problem.x_leaf, x_points)
    return pt.sum(piece_weights * integrand)


def build_current(problem: Problem) -> Any:
    """The current library path: one 64-point Gauss-Legendre integral."""
    lower, upper = (
        pt.constant(problem.domain[0], dtype="float64"),
        pt.constant(problem.domain[1], dtype="float64"),
    )
    return _integrate_piece(problem, lower, upper, kind="gl", n=64)


def build_composite_gl(problem: Problem, panels: int, n: int) -> Any:
    """Composite Gauss-Legendre on a uniform panel grid (no symbolic split)."""
    edges = np.linspace(problem.domain[0], problem.domain[1], panels + 1)
    pieces = [
        _integrate_piece(
            problem,
            pt.constant(float(a), dtype="float64"),
            pt.constant(float(b), dtype="float64"),
            kind="gl",
            n=n,
        )
        for a, b in itertools.pairwise(edges)
    ]
    return _sum_terms(pieces)


def build_split(
    problem: Problem,
    *,
    kind: str,
    n: int,
    truncation: float = 3.0,
) -> Any:
    """Split at symbolic kinks and integrate each piece with *kind*."""
    roots = find_kink_roots(problem)
    if not roots:
        return build_current(problem)
    root_tensors = roots_to_pytensor(problem, roots)
    lower = pt.constant(problem.domain[0], dtype="float64")
    upper = pt.constant(problem.domain[1], dtype="float64")
    points = _sorted_clipped_points(root_tensors, lower, upper)
    edges = [lower, *points, upper]
    pieces = []
    for index in range(len(edges) - 1):
        left = edges[index]
        right = edges[index + 1]
        left_breakpoint = index > 0
        right_breakpoint = index < len(edges) - 2
        pieces.append(
            _integrate_piece(
                problem,
                left,
                right,
                kind=kind,
                n=n,
                left_breakpoint=left_breakpoint,
                right_breakpoint=right_breakpoint,
                truncation=truncation,
            )
        )
    return _sum_terms(pieces)


def reference_integral(problem: Problem, values: dict[str, float]) -> float:
    """Reference integral with scipy.integrate.quad, split at known kinks."""
    roots = find_kink_roots(problem)
    numeric_roots: list[float] = []
    substitutions = {sp.Symbol(name): float(value) for name, value in values.items()}
    for root in roots:
        try:
            value = complex(root.subs(substitutions).evalf())
        except Exception:  # noqa: BLE001, S112
            continue
        if (
            abs(value.imag) < 1e-12
            and problem.domain[0] < value.real < problem.domain[1]
        ):
            numeric_roots.append(value.real)
    edges = [problem.domain[0], *sorted(set(numeric_roots)), problem.domain[1]]
    parameter_args = [float(values[name]) for name in problem.param_names]

    def integrand(value: float) -> float:
        result = problem.raw_fn(np.array([value], dtype=np.float64), *parameter_args)
        return float(np.asarray(result).reshape(-1)[0])

    total = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        for left, right in itertools.pairwise(edges):
            piece, _ = quad(
                integrand,
                left,
                right,
                epsabs=1e-13,
                epsrel=1e-13,
                limit=300,
            )
            total += piece
    return total


def relative_error(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), 1e-300)


def run_report() -> bool:
    """Run the benchmark and checks, print a report, return True on success."""
    expression = "1+0.1*abs(x)+sin(sqrt(abs(alpha*x+0.1)))"
    domain = (-20.0, 20.0)
    alpha = 7.0
    problem = make_problem(
        expression,
        x_name="x",
        domain=domain,
        parameter_values={"alpha": alpha},
    )
    reference = reference_integral(problem, {"alpha": alpha})
    values = {"alpha": alpha}

    print("pyhs3 issue #510 prototype")
    print(f"expression: {expression}")
    print(f"domain: {domain}, alpha={alpha}")
    print(f"reference scipy quad: {reference:.15g}")
    print()
    print(f"{'method':<42} {'nodes':>6} {'rel. error':>12}")
    print("-" * 64)

    methods: list[tuple[str, Any, int]] = []
    methods.append(("current GL64", build_current(problem), 64))
    for panels, order in ((8, 8), (16, 32)):
        methods.append(
            (
                f"composite GL ({panels} x {order})",
                build_composite_gl(problem, panels, order),
                panels * order,
            )
        )
    methods.append(
        ("symbolic split + GL96", build_split(problem, kind="gl", n=96), 3 * 96)
    )
    methods.append(
        (
            "symbolic split + mapped GL64",
            build_split(problem, kind="mapped_gl", n=64),
            3 * 64,
        )
    )
    methods.append(
        (
            "symbolic split + mapped GL96",
            build_split(problem, kind="mapped_gl", n=96),
            3 * 96,
        )
    )
    methods.append(
        (
            "symbolic split + tanh-sinh (64, T=3)",
            build_split(problem, kind="tanh_sinh", n=64, truncation=3.0),
            3 * 64,
        )
    )
    methods.append(
        (
            "symbolic split + tanh-sinh (128, T=3)",
            build_split(problem, kind="tanh_sinh", n=128, truncation=3.0),
            3 * 128,
        )
    )

    all_ok = True
    for label, symbolic, nodes in methods:
        value = problem.evaluate(symbolic)
        error = relative_error(value, reference)
        print(f"{label:<42} {nodes:>6} {error:>12.3e}")

    # Accuracy across several alpha values for the recommended strategy.
    print()
    print("mapped split accuracy across alpha:")
    mapped_expr = build_split(problem, kind="mapped_gl", n=64)
    mapped_fn = problem.compile(mapped_expr)
    for test_alpha in (0.5, 2.0, 7.0, 10.0, 0.001):
        test_values = {"alpha": test_alpha}
        value = float(
            np.asarray(mapped_fn(*problem.argument_values(test_values))).reshape(-1)[0]
        )
        ref = reference_integral(problem, test_values)
        error = relative_error(value, ref)
        print(f"  alpha={test_alpha:<7g} rel. error={error:.3e}")
        all_ok &= error < 1e-10

    # Gradient with respect to the parameter.
    alpha_var = problem.param_vars["alpha"]
    gradient = pt.grad(mapped_expr, alpha_var)
    grad_fn = problem.compile([mapped_expr, gradient])
    value, analytic = grad_fn(*problem.argument_values(values))
    step = 1e-6
    plus = mapped_fn(*problem.argument_values({"alpha": alpha + step}))
    minus = mapped_fn(*problem.argument_values({"alpha": alpha - step}))
    numeric = (
        float(np.asarray(plus).reshape(-1)[0]) - float(np.asarray(minus).reshape(-1)[0])
    ) / (2.0 * step)
    grad_error = abs(float(np.asarray(analytic).reshape(-1)[0]) - numeric) / abs(
        numeric
    )
    print()
    print(
        f"gradient wrt alpha at {alpha}: analytic={float(np.asarray(analytic).reshape(-1)[0]):.9g} "
        f"finite_diff={numeric:.9g} rel={grad_error:.2e}"
    )
    all_ok &= grad_error < 1e-5

    # Related expressions: smooth control and different kink geometries.
    print()
    print("related expressions (mapped split, n=64):")
    cases = [
        ("exp(-0.5*x^2)", "x", (-10.0, 10.0), {}, 1.0),
        ("1+abs(x^2-1)", "x", (-3.0, 3.0), {}, 1.0),
        ("sqrt(x)", "x", (0.0, 1.0), {}, 1.0),
        ("sqrt(abs(x^2-alpha^2))", "x", (-2.0, 2.0), {"alpha": 0.7}, 1.0),
        ("exp(-0.5*x^2)*sqrt(abs(x))", "x", (-5.0, 5.0), {}, 1.0),
    ]
    for expression_text, x_name, expr_domain, pvals, scale in cases:
        case_problem = make_problem(
            expression_text,
            x_name=x_name,
            domain=expr_domain,
            parameter_values=pvals,
        )
        symbolic = build_split(case_problem, kind="mapped_gl", n=64)
        fn = case_problem.compile(symbolic)
        value = float(
            np.asarray(fn(*case_problem.argument_values(pvals))).reshape(-1)[0]
        )
        if expression_text == "exp(-0.5*x^2)":
            ref = math.sqrt(2.0 * math.pi) * scale
        else:
            ref = reference_integral(case_problem, pvals)
        error = relative_error(value, ref)
        print(
            f"  {expression_text:<34} roots={len(find_kink_roots(case_problem))} "
            f"rel. error={error:.3e}"
        )
        all_ok &= error < 1e-10

    # Show the tanh-sinh caveat on a smooth narrow Gaussian.
    smooth = make_problem(
        "exp(-0.5*x^2)",
        x_name="x",
        domain=(-10.0, 10.0),
        parameter_values={},
    )
    ts64 = _integrate_piece(
        smooth,
        pt.constant(-10.0, dtype="float64"),
        pt.constant(10.0, dtype="float64"),
        kind="tanh_sinh",
        n=64,
        truncation=3.0,
    )
    ts_value = smooth.evaluate(ts64)
    ts_error = relative_error(ts_value, math.sqrt(2.0 * math.pi))
    print()
    print(
        f"tanh-sinh note: on smooth exp(-x^2/2), n=64 T=3 gives rel. error {ts_error:.2e}"
    )
    print(
        "  (use a large enough n / suitable T, and avoid T>=3.2 where tanh rounds to +-1)"
    )

    print()
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
    return all_ok


if __name__ == "__main__":
    raise SystemExit(0 if run_report() else 1)
