#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC Model Context Protocol (MCP) Server
Implements strongly typed JSON-RPC 2.0 photonic design tools grounded in the
220 nm SOI Knowledge Base with automated physical guardrail validation and
structured error diagnostics for closed-loop ReAct self-healing.
"""

import json
import os
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field, ValidationError

try:
    from mcp.server.fastmcp import FastMCP
    HAS_FASTMCP = True
except Exception:
    HAS_FASTMCP = False

KB_PATH = Path(__file__).resolve().parent.parent / "knowledge_base" / "soi_220nm_pdk.json"


def load_knowledge_base() -> Dict[str, Any]:
    with open(KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def sellmeier_si(wl_um: float) -> float:
    kb = load_knowledge_base()["dispersion_models"]["Si_Sellmeier_um"]
    w2 = wl_um ** 2
    n2 = (
        1.0
        + kb["B1"] * w2 / (w2 - kb["C1_sq"])
        + kb["B2"] * w2 / (w2 - kb["C2_sq"])
        + kb["B3"] * w2 / (w2 - kb["C3_sq"])
    )
    return float(np.sqrt(n2))


def sellmeier_sio2(wl_um: float) -> float:
    kb = load_knowledge_base()["dispersion_models"]["SiO2_Sellmeier_um"]
    w2 = wl_um ** 2
    n2 = (
        1.0
        + kb["B1"] * w2 / (w2 - kb["C1_sq"])
        + kb["B2"] * w2 / (w2 - kb["C2_sq"])
        + kb["B3"] * w2 / (w2 - kb["C3_sq"])
    )
    return float(np.sqrt(n2))


# ---------------------------------------------------------------------------
# Strongly Typed Pydantic Tool Schemas (Anti-Hallucination Parameter Validation)
# ---------------------------------------------------------------------------

class SlotFEMRequest(BaseModel):
    w_rail_nm: float = Field(..., ge=100.0, le=600.0, description="Silicon rail width (nm)")
    w_slot_nm: float = Field(..., ge=50.0, le=300.0, description="Slot gap width (nm)")
    h_core_nm: float = Field(220.0, ge=150.0, le=500.0, description="Silicon height (nm)")
    wavelength_um: float = Field(1.55, ge=1.20, le=2.00, description="Operating wavelength (um)")
    n_clad: float = Field(1.333, ge=1.00, le=1.60, description="Top cladding refractive index")
    mesh_core_nm: float = Field(15.0, ge=2.0, le=80.0, description="Core mesh element size (nm)")


class LayoutDRCRequest(BaseModel):
    component_type: str = Field(..., description="Component: strip_wg, mmi1x2, ring_single, mzi")
    width_nm: float = Field(450.0, description="Waveguide width (nm)")
    gap_nm: float = Field(180.0, description="Coupling gap (nm)")
    radius_um: float = Field(10.0, description="Bend/ring radius (um)")
    output_gds: Optional[str] = Field(None, description="Output GDSII path")


# ---------------------------------------------------------------------------
# Core Tool Implementations (Callable both via MCP Server and Direct Harness)
# ---------------------------------------------------------------------------

def solve_slot_fem_tool(params: Dict[str, Any]) -> Dict[str, Any]:
    """Full-vectorial FEM modal solver with KB physical guardrail verification."""
    t0 = time.perf_counter()
    kb = load_knowledge_base()
    guards = kb["numerical_guardrails"]

    try:
        req = SlotFEMRequest(**params)
    except ValidationError as exc:
        return {
            "status": "SCHEMA_ERROR",
            "diagnostic": f"Input parameter schema violation: {exc.errors()}",
            "suggested_action": "Clamp geometric/wavelength parameters within SOI 220nm PDK bounds.",
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }

    # Physical guardrail: reject under-resolved slot meshes before wasting CPU
    if req.mesh_core_nm > guards["fem_max_mesh_core_nm"]:
        return {
            "status": "GUARDRAIL_REJECTED",
            "diagnostic": (
                f"Requested core mesh ({req.mesh_core_nm} nm) exceeds PDK guardrail "
                f"({guards['fem_max_mesh_core_nm']} nm) for sub-wavelength slot confinement."
            ),
            "suggested_action": f"Refine mesh_core_nm <= {guards['fem_slot_recommended_mesh_nm']} nm.",
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }

    from shapely.geometry import Polygon
    from skfem import Basis, ElementTriP0, Mesh
    from femwell.mesh import mesh_from_OrderedDict
    from femwell.maxwell.waveguide import compute_modes

    w_rail = req.w_rail_nm * 1e-3
    w_slot = req.w_slot_nm * 1e-3
    h_core = req.h_core_nm * 1e-3
    res_um = req.mesh_core_nm * 1e-3
    w_sim, h_sim = 2.6, 2.0

    poly_rail1 = Polygon([(-w_slot / 2 - w_rail, -h_core / 2), (-w_slot / 2, -h_core / 2),
                          (-w_slot / 2, h_core / 2), (-w_slot / 2 - w_rail, h_core / 2)])
    poly_rail2 = Polygon([(w_slot / 2, -h_core / 2), (w_slot / 2 + w_rail, -h_core / 2),
                          (w_slot / 2 + w_rail, h_core / 2), (w_slot / 2, h_core / 2)])
    poly_box = Polygon([(-w_sim / 2, -h_sim / 2), (w_sim / 2, -h_sim / 2),
                        (w_sim / 2, -h_core / 2), (-w_sim / 2, -h_core / 2)])
    poly_clad = Polygon([(-w_sim / 2, -h_sim / 2), (w_sim / 2, -h_sim / 2),
                         (w_sim / 2, h_sim / 2), (-w_sim / 2, h_sim / 2)])

    polygons = OrderedDict([
        ("rail1", poly_rail1),
        ("rail2", poly_rail2),
        ("box", poly_box),
        ("clad", poly_clad),
    ])
    resolutions = {
        "rail1": {"resolution": res_um, "distance": 0.05},
        "rail2": {"resolution": res_um, "distance": 0.05},
        "box": {"resolution": max(res_um * 4.0, 0.06), "distance": 0.25},
        "clad": {"resolution": max(res_um * 4.0, 0.06), "distance": 0.25},
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        msh_path = os.path.join(tmpdir, "slot.msh")
        mesh_from_OrderedDict(polygons, resolutions, filename=msh_path, default_resolution_max=0.20)
        mesh = Mesh.load(msh_path)

    n_si = sellmeier_si(req.wavelength_um)
    n_sio2 = sellmeier_sio2(req.wavelength_um)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="rail1")] = n_si ** 2
    eps[basis0.get_dofs(elements="rail2")] = n_si ** 2
    eps[basis0.get_dofs(elements="box")] = n_sio2 ** 2
    eps[basis0.get_dofs(elements="clad")] = req.n_clad ** 2

    modes = compute_modes(basis0, eps, wavelength=req.wavelength_um, num_modes=2, n_guess=1.65)
    neff = float(np.real(modes[0].n_eff))
    lo, hi = guards["neff_physical_bounds_soi_1550"]
    if not (lo <= neff <= hi):
        return {
            "status": "PHYSICS_ANOMALY",
            "diagnostic": f"Computed n_eff={neff:.5f} outside physical bounds [{lo}, {hi}].",
            "suggested_action": "Verify refractive indices and increase domain size.",
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }

    return {
        "status": "OK",
        "neff_te0": round(neff, 6),
        "n_si": round(n_si, 6),
        "n_sio2": round(n_sio2, 6),
        "mesh_nodes": int(mesh.p.shape[1]),
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def generate_layout_and_drc_tool(params: Dict[str, Any]) -> Dict[str, Any]:
    """Parametric GDSII synthesis with gdsfactory + native KLayout C++ DRC verification."""
    t0 = time.perf_counter()
    kb = load_knowledge_base()
    drc_rules = kb["drc_rules"]

    try:
        req = LayoutDRCRequest(**params)
    except ValidationError as exc:
        return {
            "status": "SCHEMA_ERROR",
            "diagnostic": f"Invalid layout schema: {exc.errors()}",
            "suggested_action": "Fix component_type or numeric fields.",
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }

    import gdsfactory as gf
    import klayout.db as kdb

    gf.gpdk.PDK.activate()
    w_um = req.width_nm * 1e-3
    g_um = req.gap_nm * 1e-3

    if req.component_type == "strip_wg":
        c = gf.components.straight(length=20.0, width=w_um)
    elif req.component_type == "ring_single":
        c = gf.components.ring_single(radius=req.radius_um, gap=g_um, length_x=2.0)
    elif req.component_type == "mmi1x2":
        c = gf.components.mmi1x2(width=w_um, width_mmi=6.0, length_mmi=32.5)
    elif req.component_type == "mzi":
        c = gf.components.mzi(delta_length=20.0)
    else:
        return {
            "status": "SCHEMA_ERROR",
            "diagnostic": f"Unsupported component_type='{req.component_type}'.",
            "suggested_action": "Choose from: strip_wg, ring_single, mmi1x2, mzi.",
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }

    out_path = req.output_gds or os.path.join(tempfile.gettempdir(), f"smart_phsoc_{req.component_type}.gds")
    c.write_gds(out_path)

    # Native KLayout C++ DRC Engine (Width & Space verification on Layer 1/0)
    ly = kdb.Layout()
    ly.read(out_path)
    top = ly.top_cell()
    dbu = ly.dbu  # typically 0.001 um (1 nm)
    layer_idx = ly.find_layer(1, 0)
    if layer_idx is None:
        return {
            "status": "DRC_ERROR",
            "diagnostic": "Silicon layer (1/0) not found in generated GDSII.",
            "suggested_action": "Check PDK layer mapping.",
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }

    reg = kdb.Region(top.begin_shapes_rec(layer_idx))
    min_w_dbu = int(round((drc_rules["min_width_si_nm"] * 1e-3) / dbu))
    min_s_dbu = int(round((drc_rules["min_space_si_nm"] * 1e-3) / dbu))

    w_violations = reg.width_check(min_w_dbu).size()
    s_violations = reg.space_check(min_s_dbu).size()
    radius_violation = 1 if (req.component_type == "ring_single" and req.radius_um < drc_rules["min_bend_radius_um"]) else 0

    total_violations = int(w_violations + s_violations + radius_violation)
    if total_violations > 0:
        return {
            "status": "DRC_VIOLATION",
            "gds_path": out_path,
            "width_violations": int(w_violations),
            "space_violations": int(s_violations),
            "bend_radius_violations": int(radius_violation),
            "diagnostic": (
                f"KLayout DRC failed with {total_violations} violation(s): "
                f"width={w_violations} (<{drc_rules['min_width_si_nm']}nm), "
                f"space={s_violations} (<{drc_rules['min_space_si_nm']}nm), "
                f"bend_radius={radius_violation} (<{drc_rules['min_bend_radius_um']}um)."
            ),
            "suggested_action": (
                f"Enforce width_nm >= {drc_rules['min_width_si_nm']}, "
                f"gap_nm >= {drc_rules['min_space_si_nm']}, "
                f"radius_um >= {drc_rules['min_bend_radius_um']}."
            ),
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }

    return {
        "status": "DRC_CLEAN",
        "gds_path": out_path,
        "width_violations": 0,
        "space_violations": 0,
        "bend_radius_violations": 0,
        "dbu_um": dbu,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


if HAS_FASTMCP:
    mcp = FastMCP("Smart-PhSoC-EPDA")

    @mcp.tool()
    def solve_slot_fem(
        w_rail_nm: float = 220.0,
        w_slot_nm: float = 100.0,
        h_core_nm: float = 220.0,
        wavelength_um: float = 1.55,
        n_clad: float = 1.333,
        mesh_core_nm: float = 15.0,
    ) -> Dict[str, Any]:
        """Solve full-vectorial FEM TE0 mode for an SOI slot waveguide with PDK guardrails."""
        return solve_slot_fem_tool(locals())

    @mcp.tool()
    def generate_layout_and_drc(
        component_type: str = "ring_single",
        width_nm: float = 450.0,
        gap_nm: float = 180.0,
        radius_um: float = 10.0,
        output_gds: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate parametric GDSII layout via gdsfactory and run native KLayout C++ DRC."""
        return generate_layout_and_drc_tool(locals())


if __name__ == "__main__":
    if HAS_FASTMCP:
        mcp.run()
    else:
        print("FastMCP not available; running standalone sanity check.")
        print(json.dumps(load_knowledge_base()["drc_rules"], indent=2))
