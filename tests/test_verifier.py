import random
import sympy as sp
from derivation_ai.verifier import SymbolicDerivationVerifier
from derivation_ai.dataset_generator import MultiDomainEngineeringGenerator

def test_symbolic_equivalence():
    F, L, b, h = sp.symbols("F L b h", positive=True)
    derived = ((F * L / 4) * (h / 2)) / (b * h**3 / 12)
    closed_form = (3 * F * L) / (2 * b * h**2)
    assert SymbolicDerivationVerifier.verify_equivalence(derived, closed_form)

def test_numerical_tolerance():
    assert SymbolicDerivationVerifier.verify_numerical_step(101.5, 100.0, rel_tol=0.02)
    assert not SymbolicDerivationVerifier.verify_numerical_step(105.0, 100.0, rel_tol=0.02)

def test_multi_domain_generators():
    rng = random.Random(123)
    gen = MultiDomainEngineeringGenerator()
    beam = gen.generate_beam_record(rng)
    thermo = gen.generate_thermo_record(rng)
    fluid = gen.generate_fluid_record(rng)

    assert "Step 4" in beam["derivation"]
    assert "Step 3" in thermo["derivation"]
    assert "Step 3" in fluid["derivation"]
  
