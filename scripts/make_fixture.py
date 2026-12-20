"""Regenerate the committed synthetic fixture in data/fixture/ (deterministic, fixed seed)."""

from __future__ import annotations

from _common import ROOT

from mre.data.synthetic import SEED, generate_raw


def main() -> None:
    out = ROOT / "data" / "fixture"
    out.mkdir(parents=True, exist_ok=True)
    eq, rt = generate_raw(seed=SEED)
    eq.to_parquet(out / "synthetic_equity.parquet")
    rt.to_parquet(out / "synthetic_rates.parquet")
    print(f"wrote {len(eq)} equity rows and {len(rt)} rate rows to {out}")


if __name__ == "__main__":
    main()
