"""Làm sạch 3 file gốc Stanford (Good et al., Nat Med 2022; doi:10.25740/qb215vz6111).

Chạy: python scripts/stanford_clean.py <Yescarta-Cohort-Data.csv> <Yescarta-Validation-Cohort-Data.csv>
                                       <Yescarta-qPCR-Results.csv> <thư_mục_ra>
Ra: stanford_patients.csv, stanford_cart_long.csv, stanford_qpcr.csv, stanford_cleaning_log.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transfer import stanford as st  # noqa: E402


def main():
    disc, val, qpcr, out = sys.argv[1], sys.argv[2], (sys.argv[3] if sys.argv[3] != "-" else None), Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    P, L, Q, log = st.clean(disc, val, qpcr)
    P.to_csv(out / "stanford_patients.csv")
    L.to_csv(out / "stanford_cart_long.csv", index=False)
    if Q is not None:
        Q.to_csv(out / "stanford_qpcr.csv", index=False)
    pd.DataFrame(log).to_csv(out / "stanford_cleaning_log.csv", index=False)
    print(f"{len(P)} BN; CRS>=2: {int(P.crs_ge2.sum())}; ICANS>=2: {int(P.icans_ge2.sum())}")


if __name__ == "__main__":
    main()
