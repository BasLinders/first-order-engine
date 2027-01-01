"""Tiny comparison helper shared by the R validation notebooks.

Each notebook collects (FOE value, R value) pairs in a `Checks` object and
prints a pass/fail table at the end. `report()` raises if anything failed, so
running a notebook top-to-bottom (e.g. `jupyter nbconvert --execute`) doubles
as a test.
"""

import math

import pandas as pd


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, foe, r, atol=1e-8, rtol=0.0):
        """Pass if |foe - r| <= atol + rtol * |r|. Infinities must match exactly."""
        foe, r = float(foe), float(r)
        if math.isinf(foe) or math.isinf(r):
            ok = foe == r
            diff = 0.0 if ok else math.inf
        else:
            diff = abs(foe - r)
            ok = diff <= atol + rtol * abs(r)
        self.rows.append(
            {"check": name, "FOE": foe, "R": r, "abs_diff": diff,
             "tolerance": f"atol={atol:g}, rtol={rtol:g}", "pass": ok}
        )
        return ok

    def add_equal(self, name, foe, r):
        """Pass if the two values are exactly equal (labels, decisions, counts)."""
        self.rows.append(
            {"check": name, "FOE": foe, "R": r, "abs_diff": None,
             "tolerance": "exact", "pass": foe == r}
        )
        return foe == r

    def table(self):
        return pd.DataFrame(self.rows)

    def report(self):
        df = self.table()
        n_fail = int((~df["pass"]).sum())
        print(f"{len(df)} checks, {len(df) - n_fail} passed, {n_fail} failed")
        with pd.option_context("display.max_rows", None, "display.width", 200,
                               "display.float_format", "{:.6g}".format):
            failed = df[~df["pass"]]
            if n_fail:
                print(failed.to_string())
            numeric = df[df["abs_diff"].notna()].copy()
            if not numeric.empty:
                numeric["abs_diff"] = numeric["abs_diff"].astype(float)
                print("\nLargest differences:")
                print(numeric.nlargest(5, "abs_diff")[["check", "FOE", "R", "abs_diff", "tolerance"]]
                      .to_string(index=False))
        if n_fail:
            raise AssertionError(f"{n_fail} check(s) did not match R")
        return df


# Dunnett's single-step test in base R (roadmap C2.1; docs/dev/derivations/multiplicity.md,
# section 3): the coverage integral by `integrate`, split where the integrand steps, and the
# critical value by `uniroot`. Written from the derivation, independent of FOE's quadrature.
DUNNETT_R = r"""
dunnett_cover <- function(cc, lam, two_sided) {
  s <- sqrt(1 - lam^2)
  f <- function(u) vapply(u, function(v) {
    up <- pnorm((cc - lam * v) / s)
    dnorm(v) * prod(if (two_sided) up - pnorm((-cc - lam * v) / s) else up)
  }, numeric(1))
  steps <- if (two_sided) c(cc / lam, -cc / lam) else cc / lam
  br <- sort(unique(c(-14, steps[abs(steps) < 14], 14)))
  sum(vapply(seq_len(length(br) - 1), function(i)
    integrate(f, br[i], br[i + 1], rel.tol = 1e-12, abs.tol = 1e-15,
              subdivisions = 2000L)$value, numeric(1)))
}
dunnett_c <- function(lam, alpha, two_sided = TRUE) {
  sides <- if (two_sided) 2 else 1
  if (length(lam) == 1) return(qnorm(1 - alpha / sides))
  lo <- qnorm(1 - alpha / sides) - 1e-6
  hi <- qnorm(1 - alpha / (sides * length(lam))) + 1e-6
  uniroot(function(cc) dunnett_cover(cc, lam, two_sided) - (1 - alpha), c(lo, hi),
          tol = 1e-13)$root
}
dunnett_level <- function(alpha, sizes, two_sided = TRUE) {
  n0 <- sizes[1]
  ns <- sizes[-1]
  ns <- ns[ns > 0]
  if (length(ns) <= 1) return(alpha)
  cc <- dunnett_c(sqrt(ns / (ns + n0)), alpha, two_sided)
  if (two_sided) 2 * pnorm(-cc) else pnorm(-cc)
}
"""


def dunnett_level_r(alpha, sizes, alternative="two-sided"):
    """Dunnett's per-comparison level computed in R (DUNNETT_R), sizes control first."""
    import rpy2.robjects as ro

    if not ro.r("exists('dunnett_level')")[0]:
        ro.r(DUNNETT_R)
    two = "TRUE" if str(getattr(alternative, "value", alternative)
                        ) == "two-sided" else "FALSE"
    vec = ", ".join(repr(float(n)) for n in sizes)
    return float(ro.r(f"dunnett_level({float(alpha)!r}, c({vec}), {two})")[0])
