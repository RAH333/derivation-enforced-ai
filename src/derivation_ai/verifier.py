import sympy as sp

class SymbolicDerivationVerifier:
    """Deterministic SymPy gate enforcing step-by-step causal derivations (X -> S1 -> ... -> Y)."""

    @staticmethod
    def verify_equivalence(proposed_expr: sp.Expr, expected_expr: sp.Expr) -> bool:
        """Verifies algebraic equivalence between proposed and ground-truth equations."""
        return sp.simplify(proposed_expr - expected_expr) == 0

    @staticmethod
    def verify_numerical_step(pred_val: float, target_val: float, rel_tol: float = 0.02) -> bool:
        """Verifies numerical accuracy of an intermediate state transition within tolerance."""
        if target_val == 0.0:
            return abs(pred_val) < 1e-4
        return abs(pred_val - target_val) / abs(target_val) <= rel_tol
