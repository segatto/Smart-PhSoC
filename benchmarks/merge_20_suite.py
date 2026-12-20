#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge Part 1 (10 FEM) + Part 2A (10 PyMeep MPI-12) + Part 2B (10 Lumerical FDTD) into unified 20-topology audited table."""

import json
from pathlib import Path
import pandas as pd

RES_DIR = Path(__file__).resolve().parent.parent / "results"

def main():
    fem = json.loads((RES_DIR / "suite_20_part1_fem.json").read_text())
    mp_rows = json.loads((RES_DIR / "suite_20_part2a_meep_mpi.json").read_text())
    lum_map = {r["ID"]: r for r in json.loads((RES_DIR / "suite_20_part2b_lumerical.json").read_text())}

    all_rows = []
    for r in fem:
        r["T_OS_dev_s"] = r["T_OS_s"]
        r["T_OS_total_s"] = r["T_OS_s"]
        all_rows.append(r)

    for r in mp_rows:
        lr = lum_map[r["ID"]]
        rel_err = abs(r["Val_OS"] - lr["Val_Ref"]) / max(abs(lr["Val_Ref"]), 1e-9) * 100.0
        all_rows.append({
            "ID": r["ID"], "Ref": r["Ref"], "Topology": r["Topology"],
            "Domain": "2D Full-Wave FDTD (MPI-12)", "Metric": r["Metric"], "Lit_Note": "",
            "Val_OS": r["Val_OS"], "Val_Ref": lr["Val_Ref"],
            "T_OS_s": r["T_OS_dev_s"], "T_OS_dev_s": r["T_OS_dev_s"], "T_OS_total_s": r["T_OS_total_s"],
            "T_Ref_s": lr["T_Ref_s"], "Rel_Err_pct": rel_err,
            "DRC_Violations": lr["DRC_Violations"], "Baseline": "Lumerical FDTD",
        })

    df = pd.DataFrame(all_rows).sort_values("ID")
    df.to_csv(RES_DIR / "suite_20_oe_audited_real.csv", index=False)
    (RES_DIR / "suite_20_oe_audited_real.json").write_text(json.dumps(all_rows, indent=2))
    print("\n=== ALL 20 AUDITED PAIRED TOPOLOGIES (100% LUMERICAL MODE / FDTD) ===")
    print(df[["ID", "Ref", "Domain", "Val_OS", "Val_Ref", "T_OS_dev_s", "T_Ref_s", "Rel_Err_pct", "DRC_Violations"]].to_string(index=False))

if __name__ == "__main__":
    main()
