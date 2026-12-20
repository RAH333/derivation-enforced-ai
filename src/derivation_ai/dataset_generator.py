import json
import random
from pathlib import Path
import sympy as sp
from .verifier import SymbolicDerivationVerifier

class MultiDomainEngineeringGenerator:
    """Generates paired intuitive (X -> Y) and derivation-enforced (X -> S1..Sn -> Y) datasets."""

    def __init__(self):
        self.verifier = SymbolicDerivationVerifier()
        # Solid Mechanics symbols
        self.F, self.L, self.b, self.h = sp.symbols("F L b h", positive=True)
        # Thermodynamics symbols
        self.T_hot, self.T_cold, self.Q_in = sp.symbols("T_hot T_cold Q_in", positive=True)
        # Fluid Mechanics symbols
        self.rho, self.v, self.D, self.mu, self.L_pipe, self.f_d = sp.symbols(
            "rho v D mu L_pipe f_d", positive=True
        )

    def generate_beam_record(self, rng: random.Random) -> dict:
        F_val = round(rng.uniform(1500.0, 20000.0), 1)
        L_val = round(rng.uniform(1.5, 6.0), 2)
        b_val = round(rng.uniform(0.04, 0.20), 3)
        h_val = round(rng.uniform(0.08, 0.45), 3)

        S1_M = (self.F * self.L) / 4
        S2_I = (self.b * self.h**3) / 12
        S3_c = self.h / 2
        Y_sigma = sp.simplify((S1_M * S3_c) / S2_I)

        assert self.verifier.verify_equivalence(
            Y_sigma, (3 * self.F * self.L) / (2 * self.b * self.h**2)
        )

        subs = {self.F: F_val, self.L: L_val, self.b: b_val, self.h: h_val}
        M_num = float(S1_M.evalf(subs=subs))
        I_num = float(S2_I.evalf(subs=subs))
        c_num = float(S3_c.evalf(subs=subs))
        sigma_mpa = float(Y_sigma.evalf(subs=subs)) / 1e6

        prompt = (
            f"[Solid Mechanics] Calculate the maximum bending stress (in MPa) in a simply supported "
            f"rectangular beam of length L = {L_val} m, width b = {b_val} m, and height h = {h_val} m "
            f"carrying a central point load F = {F_val} N."
        )
        intuitive = f"Maximum bending stress = {sigma_mpa:.4f} MPa"
        derivation = (
            f"Step 1 (Maximum Bending Moment): M = (F * L) / 4 = ({F_val} * {L_val}) / 4 = {M_num:.4f} N·m\n"
            f"Step 2 (Area Moment of Inertia): I = (b * h^3) / 12 = ({b_val} * {h_val}^3) / 12 = {I_num:.8f} m^4\n"
            f"Step 3 (Neutral Axis Distance): c = h / 2 = {h_val} / 2 = {c_num:.4f} m\n"
            f"Step 4 (Maximum Bending Stress): sigma = (M * c) / I = ({M_num:.4f} * {c_num:.4f}) / {I_num:.8f} = {sigma_mpa:.4f} MPa"
        )
        return {"domain": "solid_mechanics", "prompt": prompt, "intuitive": intuitive, "derivation": derivation}

    def generate_thermo_record(self, rng: random.Random) -> dict:
        T_c_val = round(rng.uniform(280.0, 350.0), 1)
        T_h_val = round(rng.uniform(600.0, 1400.0), 1)
        Q_in_val = round(rng.uniform(50.0, 500.0), 1)

        S1_eta = 1 - (self.T_cold / self.T_hot)
        S2_W_net = S1_eta * self.Q_in
        Y_Q_out = sp.simplify(self.Q_in - S2_W_net)

        assert self.verifier.verify_equivalence(
            Y_Q_out, self.Q_in * (self.T_cold / self.T_hot)
        )

        subs = {self.T_hot: T_h_val, self.T_cold: T_c_val, self.Q_in: Q_in_val}
        eta_num = float(S1_eta.evalf(subs=subs))
        W_num = float(S2_W_net.evalf(subs=subs))
        Q_out_num = float(Y_Q_out.evalf(subs=subs))

        prompt = (
            f"[Thermodynamics] A reversible Carnot heat engine operates between a high-temperature "
            f"reservoir at T_hot = {T_h_val} K and a sink at T_cold = {T_c_val} K. If heat input "
            f"Q_in = {Q_in_val} kJ, calculate the heat rejected Q_out (in kJ)."
        )
        intuitive = f"Heat rejected Q_out = {Q_out_num:.4f} kJ"
        derivation = (
            f"Step 1 (Carnot Thermal Efficiency): eta = 1 - (T_cold / T_hot) = 1 - ({T_c_val} / {T_h_val}) = {eta_num:.6f}\n"
            f"Step 2 (Net Work Output): W_net = eta * Q_in = {eta_num:.6f} * {Q_in_val} = {W_num:.4f} kJ\n"
            f"Step 3 (Energy Balance for Heat Rejected): Q_out = Q_in - W_net = {Q_in_val} - {W_num:.4f} = {Q_out_num:.4f} kJ"
        )
        return {"domain": "thermodynamics", "prompt": prompt, "intuitive": intuitive, "derivation": derivation}

    def generate_fluid_record(self, rng: random.Random) -> dict:
        rho_val = 998.0
        mu_val = 0.001002
        v_val = round(rng.uniform(0.5, 4.5), 2)
        D_val = round(rng.uniform(0.05, 0.30), 3)
        L_val = round(rng.uniform(10.0, 100.0), 1)
        f_val = round(rng.uniform(0.015, 0.032), 4)

        S1_Re = (self.rho * self.v * self.D) / self.mu
        S2_q = (self.rho * self.v**2) / 2
        Y_dP = sp.simplify(self.f_d * (self.L_pipe / self.D) * S2_q)

        assert self.verifier.verify_equivalence(
            Y_dP, (self.f_d * self.L_pipe * self.rho * self.v**2) / (2 * self.D)
        )

        subs = {
            self.rho: rho_val, self.mu: mu_val, self.v: v_val,
            self.D: D_val, self.L_pipe: L_val, self.f_d: f_val
        }
        Re_num = float(S1_Re.evalf(subs=subs))
        q_num = float(S2_q.evalf(subs=subs))
        dP_kpa = float(Y_dP.evalf(subs=subs)) / 1000.0

        prompt = (
            f"[Fluid Mechanics] Water (rho = {rho_val} kg/m^3, mu = {mu_val} Pa·s) flows at velocity "
            f"v = {v_val} m/s through a circular pipe of diameter D = {D_val} m and length L = {L_val} m "
            f"with Darcy friction factor f = {f_val}. Verify flow regime and calculate pressure drop dP (in kPa)."
        )
        intuitive = f"Pressure drop dP = {dP_kpa:.4f} kPa"
        derivation = (
            f"Step 1 (Reynolds Number): Re = (rho * v * D) / mu = ({rho_val} * {v_val} * {D_val}) / {mu_val} = {Re_num:.1f} (Turbulent)\n"
            f"Step 2 (Dynamic Pressure): q = (rho * v^2) / 2 = ({rho_val} * {v_val}^2) / 2 = {q_num:.4f} Pa\n"
            f"Step 3 (Darcy-Weisbach Pressure Drop): dP = f * (L / D) * q = {f_val} * ({L_val} / {D_val}) * {q_num:.4f} = {dP_kpa:.4f} kPa"
        )
        return {"domain": "fluid_mechanics", "prompt": prompt, "intuitive": intuitive, "derivation": derivation}

    def export_jsonl(
        self,
        samples_per_domain: int,
        intuitive_path: str,
        derivation_path: str,
        seed: int = 42,
    ) -> int:
        rng = random.Random(seed)
        Path(intuitive_path).parent.mkdir(parents=True, exist_ok=True)
        Path(derivation_path).parent.mkdir(parents=True, exist_ok=True)

        generators = [
            self.generate_beam_record,
            self.generate_thermo_record,
            self.generate_fluid_record,
        ]
        count = 0
        with open(intuitive_path, "w", encoding="utf-8") as f_int, \
             open(derivation_path, "w", encoding="utf-8") as f_der:
            for gen in generators:
                for _ in range(samples_per_domain):
                    rec = gen(rng)
                    f_int.write(json.dumps({
                        "domain": rec["domain"],
                        "instruction": rec["prompt"],
                        "output": rec["intuitive"],
                    }) + "\n")
                    f_der.write(json.dumps({
                        "domain": rec["domain"],
                        "instruction": rec["prompt"],
                        "output": rec["derivation"],
                    }) + "\n")
                    count += 1
        return count
