"""Core data models for parametric, stochastic, and context-sensitive L-systems."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple


SAFE_MATH_ENV: Dict[str, object] = {
    "pi": math.pi,
    "tau": math.tau,
    "e": math.e,
    "hept_angle": 360.0 / 7.0,
    "golden_angle": 137.50776405003785,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
    "pow": pow,
    "exp": math.exp,
    "log": math.log,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "radians": math.radians,
    "degrees": math.degrees,
}


@dataclass
class Symbol:
    """A single L-system module (e.g., ``F(1.5)``, ``@C(2,0.2,0.05)``, ``+``)."""

    char: str
    params: List[float] = field(default_factory=list)

    def __repr__(self) -> str:
        if self.params:
            p_str = ",".join(f"{p:g}" for p in self.params)
            return f"{self.char}({p_str})"
        return self.char

    def copy(self) -> "Symbol":
        return Symbol(self.char, list(self.params))


@dataclass
class ProductionRule:
    """Parametric, stochastic, conditional, and context-sensitive production rule."""

    predecessor: str
    successor: Callable[[Dict[str, float], List[float], Optional[List[float]], Optional[List[float]]], List[Symbol]]
    param_names: List[str] = field(default_factory=list)
    probability: float = 1.0
    left_context: Optional[str] = None
    left_param_names: List[str] = field(default_factory=list)
    right_context: Optional[str] = None
    right_param_names: List[str] = field(default_factory=list)
    condition: Optional[
        Callable[[Dict[str, float], List[float], Optional[List[float]], Optional[List[float]]], bool]
    ] = None

    def matches(
        self,
        symbol: Symbol,
        left_sym: Optional[Symbol],
        right_sym: Optional[Symbol],
        variables: Dict[str, float],
    ) -> bool:
        if symbol.char != self.predecessor:
            return False
        if self.param_names and len(symbol.params) < len(self.param_names):
            return False

        if self.left_context is not None:
            if left_sym is None or left_sym.char != self.left_context:
                return False
            if self.left_param_names and len(left_sym.params) < len(self.left_param_names):
                return False

        if self.right_context is not None:
            if right_sym is None or right_sym.char != self.right_context:
                return False
            if self.right_param_names and len(right_sym.params) < len(self.right_param_names):
                return False

        if self.condition is not None:
            l_params = left_sym.params if left_sym is not None else None
            r_params = right_sym.params if right_sym is not None else None
            if not self.condition(variables, symbol.params, l_params, r_params):
                return False

        return True


@dataclass
class LSystemContext:
    """Global constants, simulation directives, and ignored symbols for an L-system."""

    variables: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, str] = field(default_factory=dict)
    ignore: Set[str] = field(default_factory=lambda: {"+", "-", "&", "^", "/", "\\", "|", "$", "!", "@M", "@K"})

    def set(self, key: str, value: object) -> None:
        if isinstance(value, (int, float)):
            self.variables[key] = float(value)
        else:
            self.metadata[key] = str(value)

    def get(self, key: str, default: object = None) -> object:
        if key in self.variables:
            return self.variables[key]
        if key in self.metadata:
            return self.metadata[key]
        return default

    def copy(self) -> "LSystemContext":
        return LSystemContext(
            variables=dict(self.variables),
            metadata=dict(self.metadata),
            ignore=set(self.ignore),
        )
