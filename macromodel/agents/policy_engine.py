# policy_engine.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Union
import numpy as np
import re

# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

VectorSpec = Union[np.ndarray, Dict[Union[int, str], float], None]

@dataclass
class PolicyShock:
    """
    One 'shock' scheduled at a specific model time t.
    - Scalars: VAT, income/profit taxes, social insurance rates
    - Per-industry: carbon price (by ICIO or SIC tokens), investment push multipliers
    - Macro: savings rate nudge (pp)
    """
    # Scalars (optional)
    vat: Optional[float] = None
    income_tax: Optional[float] = None
    profit_tax: Optional[float] = None
    employee_si: Optional[float] = None
    employer_si: Optional[float] = None

    # Per-industry controls (either give 'spec' or 'sic' form; both optional)
    carbon_tax_per_ton_by_industry: VectorSpec = None        # ICIO array or dict ('C19': 120, 3: 45.0, ...)
    carbon_tax_by_sic07: Optional[Dict[str, float]] = None   # SIC tokens ('A','10.1','20.11+20.13','H49','J62-63',...)
    carbon_tax_default_per_ton: Optional[float] = None       # fallback if not set in spec/sic

    investment_push_multiplier_by_industry: VectorSpec = None
    investment_push_by_sic07: Optional[Dict[str, float]] = None
    investment_push_default: Optional[float] = None          # default multiplier (e.g., 1.0)

    # Macro signal (optional)
    savings_rate_delta: Optional[float] = None

    notes: str = ""

@dataclass
class PolicyEngine:
    """
    Lightweight policy layer with two entry points:
      - apply_pre(t, country): scalars + investment push (run BEFORE firms/markets)
      - apply_post(t, country): carbon tax booking using realised emissions (AFTER)
    """
    schedule: Dict[int, PolicyShock] = field(default_factory=dict)  # map t -> PolicyShock
    industry_key_aliases: Dict[str, str] = field(default_factory=dict)  # user label -> ICIO code

    # --------- Convenience ----------
    def print_industry_legend(self, firms) -> None:
        codes = getattr(firms, "industries", [])
        print(f"{'idx':>4}  code")
        print("---------------")
        for i, c in enumerate(codes):
            print(f"{i:>4}  {c}")

    # --------- PRE phase (scalars + investment push) ----------
    def apply_pre(self, t: int, country) -> None:
        shock = self.schedule.get(t)
        if not shock:
            return
        g, f = country.central_government, country.firms
        inds = f.states["Industry"]                    # firm -> industry index
        industries = getattr(f, "industries", [])

        # Scalars (set only if provided and present in government state)
        def _set_if(name: str, val: Optional[float]):
            if val is not None and hasattr(g, "states") and name in g.states:
                g.states[name] = float(val)

        _set_if("Value-added Tax", shock.vat)
        _set_if("Income Tax", shock.income_tax)
        _set_if("Profit Tax", shock.profit_tax)
        _set_if("Employee Social Insurance Tax", shock.employee_si)
        _set_if("Employer Social Insurance Tax", shock.employer_si)

        # Investment push (optional)
        if any([
            shock.investment_push_multiplier_by_industry is not None,
            shock.investment_push_by_sic07 is not None,
            shock.investment_push_default is not None,
        ]):
            mult = resolve_vec(
                industries,
                spec=shock.investment_push_multiplier_by_industry,
                sic=shock.investment_push_by_sic07,
                default=shock.investment_push_default or 1.0,
                aliases=self.industry_key_aliases,
            )

            # scale most-recent targets if they exist
            if hasattr(f.ts, "target_capital_inputs_production") and f.ts.target_capital_inputs_production:
                f.ts.target_capital_inputs_production[-1] *= mult[inds]
            if hasattr(f.ts, "target_capital_inputs") and f.ts.target_capital_inputs:
                f.ts.target_capital_inputs[-1] *= mult[inds]

    # --------- POST phase (book carbon tax using realised emissions) ----------
    def apply_post(self, t: int, country) -> None:
        """Book carbon tax and any post-realisation signals (uses realised period-t data).
        Falls back to country totals if per-firm emissions series are absent.
        """
        shock = self.schedule.get(t)
        if not shock:
            return

        g, f, econ = country.central_government, country.firms, country.economy
        inds = f.states["Industry"]
        industries = getattr(f, "industries", [])

        # Carbon tax (optional)
        if any([
            shock.carbon_tax_per_ton_by_industry is not None,
            shock.carbon_tax_by_sic07 is not None,
            shock.carbon_tax_default_per_ton is not None,
        ]):
            price_vec = resolve_vec(
                industries,
                spec=shock.carbon_tax_per_ton_by_industry,
                sic=shock.carbon_tax_by_sic07,
                default=shock.carbon_tax_default_per_ton or 0.0,
                aliases=self.industry_key_aliases,
            )

            # Try firm-level emissions first
            def _current_or_none(series_name: str):
                try:
                    return f.ts.current(series_name)
                except Exception:
                    return None

            inputs_e = _current_or_none("inputs_emissions")
            capital_e = _current_or_none("capital_emissions")

            if inputs_e is not None and capital_e is not None:
                # per-firm path (preferred)
                firm_emissions_tonnes = (inputs_e + capital_e)  # shape (n_firms,)
                revenue = float(np.nansum(firm_emissions_tonnes * price_vec[inds]))
            else:
                # fallback: use country totals and an average price across firms
                tot_inputs = float(getattr(f, "get_total_inputs_emissions", lambda: 0.0)())
                tot_capital = float(getattr(f, "get_total_capital_emissions", lambda: 0.0)())
                total_emissions = tot_inputs + tot_capital  # tonnes

                # average price weighted equally across firms' industries (simple + safe)
                try:
                    avg_price = float(np.nanmean(price_vec[inds])) if len(inds) else float(np.nanmean(price_vec))
                except Exception:
                    avg_price = float(np.nanmean(price_vec))
                revenue = total_emissions * avg_price

            if not hasattr(g.ts, "carbon_tax_revenue"):
                g.ts.carbon_tax_revenue = []
            g.ts.carbon_tax_revenue.append(revenue)

            if hasattr(g.ts, "taxes_on_products") and g.ts.taxes_on_products:
                g.ts.taxes_on_products[-1] += revenue

        # Optional macro savings shock
        if shock.savings_rate_delta is not None:
            if not hasattr(econ.ts, "savings_rate_shock"):
                econ.ts.savings_rate_shock = []
            econ.ts.savings_rate_shock.append(float(shock.savings_rate_delta))

    # --------- Back-compat: apply() calls POST by default ----------
    def apply(self, t: int, country) -> None:
        """Backwards-compatible single-shot call; runs POST phase."""
        self.apply_post(t=t, country=country)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def resolve_vec(
    industries: list[str],
    *,
    spec: VectorSpec = None,
    sic: Optional[Dict[str, float]] = None,
    default: float = 0.0,
    aliases: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """
    Build a per-industry vector aligned to `industries` (ICIO codes).
    - spec: np.ndarray(len n) OR dict keyed by index OR dict keyed by ICIO code.
    - sic : dict keyed by SIC tokens (e.g., 'A','10.1','20.11+20.13','49.1-2','J62-63').
    - default fills all entries first.
    """
    n = len(industries)
    v = np.full(n, float(default))
    idx = {c: i for i, c in enumerate(industries)}
    aliases = aliases or {}

    # ICIO inputs
    if spec is not None:
        if isinstance(spec, np.ndarray):
            if spec.shape[0] != n:
                raise ValueError(f"Expected vector of length {n}, got {spec.shape[0]}")
            return spec.astype(float, copy=False)
        for k, val in spec.items():
            key = aliases.get(str(k), str(k)).strip()
            if key.isdigit():
                i = int(key)
            else:
                i = idx.get(key)
            if i is None or not (0 <= i < n):
                raise KeyError(f"Unknown industry key: {k!r}")
            v[i] = float(val)

    # SIC tokens (map → ICIO)
    if sic:
        for raw, val in sic.items():
            s = str(raw).replace("–", "-").replace("—", "-")
            # split combos like "23.1-4 & 23.7-9" / "20.11+20.13"
            for tok in re.split(r"[+,&/]| and ", s, flags=re.I):
                tok = tok.strip()
                if not tok:
                    continue
                code = aliases.get(tok, tok)
                code = sic_to_icio(code)
                if code in idx:
                    v[idx[code]] = float(val)

    return v


def sic_to_icio(token: str) -> str | None:
    """
    Coarse SIC(2007) → OECD ICIO aggregate mapping (by leading group/range).
    Accepts:
      - Section letters A..T
      - Group tokens like '10.1', '23.1-4', combos '20.11+20.13', 'J62-63'
      - ICIO codes directly (e.g., 'C19', 'H49', 'J62_63')
    """
    t = token.strip().upper().replace("–", "-").replace("—", "-")
    if re.fullmatch(r"[A-T]", t):
        return t
    if t in {"J58-60", "J58T60"}:
        return "J58T60"
    if t in {"J62-63", "J62_63"}:
        return "J62_63"
    # already an ICIO code?
    if re.fullmatch(r"[A-Z]\d{2}(?:T\d{2}|_\d{2})?|[A-Z]$", t):
        return t

    m = re.match(r"(\d+)", t)
    if not m:
        return None
    g = int(m.group(1))

    # A (1–3)
    if 1 <= g <= 3:   return "A"
    # B (5–9)
    if g in (5, 6):   return "B05_06"
    if g in (7, 8):   return "B07_08"
    if g == 9:        return "B09"
    # C (10–33)
    if 10 <= g <= 12: return "C10T12"
    if 13 <= g <= 15: return "C13T15"
    if g == 16:       return "C16"
    if 17 <= g <= 18: return "C17_18"
    if g == 19:       return "C19"
    if g == 20:       return "C20"
    if g == 21:       return "C21"
    if g == 22:       return "C22"
    if g == 23:       return "C23"
    if g == 24:       return "C24"
    if g == 25:       return "C25"
    if g == 26:       return "C26"
    if g == 27:       return "C27"
    if g == 28:       return "C28"
    if g == 29:       return "C29"
    if g == 30:       return "C30"
    if 31 <= g <= 33: return "C31T33"
    # D (35), E (36–39), F (41–43), G (45–47)
    if g == 35:       return "D"
    if 36 <= g <= 39: return "E"
    if 41 <= g <= 43: return "F"
    if 45 <= g <= 47: return "G"
    # H (transport splits)
    if g == 49:       return "H49"
    if g == 50:       return "H50"
    if g == 51:       return "H51"
    if g == 52:       return "H52"
    if g == 53:       return "H53"
    # I (55–56)
    if 55 <= g <= 56: return "I"
    # J (58–63)
    if 58 <= g <= 60: return "J58T60"
    if g == 61:       return "J61"
    if 62 <= g <= 63: return "J62_63"
    # K (64–66), L (68), M (69–75), N (77–82)
    if 64 <= g <= 66: return "K"
    if g == 68:       return "L"
    if 69 <= g <= 75: return "M"
    if 77 <= g <= 82: return "N"
    # O (84), P (85), Q (86–88), R (90–93), S (94–96), T (97)
    if g == 84:       return "O"
    if g == 85:       return "P"
    if 86 <= g <= 88: return "Q"
    if 90 <= g <= 93: return "R"
    if 94 <= g <= 96: return "S"
    if g == 97:       return "T"
    return None
