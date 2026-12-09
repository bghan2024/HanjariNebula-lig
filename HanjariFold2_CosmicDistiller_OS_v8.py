# -*- coding: utf-8 -*-
"""
HanjariFold2_CosmicDistiller_OS v8.1.1 (Universal Organic & Multi-Ligand OpenMM Edition)
========================================================================================

A 100% Phenix-free, CCP4-free macromolecular hydration shell generator, universal
multi-ligand / glycan / PTM / nucleic / metal parser, physical co-refinement orchestrator,
and Gemmi-based structural quality & steric auditor. Part of the HanjariNebula Engine OS Suite.

Developer
---------
- **Author:** Han Byeong-gu (hanbyeonggu@gmail.com)
- **Repository:** https://github.com/bghan2024/HanjariNebula-lig
- **Suite:** HanjariNebula Engine OS Suite (2026)

License
-------
Copyright (c) 2026 Han Byeong-gu. All rights reserved.

Dual-Use Academic & Commercial License (see ``LICENSE`` for full legal terms):
  1. **Academic & Non-Commercial Research Use:** Granted free of charge for non-profit
     academic research, educational instruction, and peer-reviewed scientific benchmarking,
     provided proper attribution and citation are maintained.
  2. **Commercial & For-Profit Use:** Strictly prohibited without a prior separate written
     commercial license agreement. This includes internal pharmaceutical/biotech R&D,
     commercial SaaS/cloud deployment, and proprietary software integration.
     For commercial licensing inquiries, contact: hanbyeonggu@gmail.com

Pipeline Architecture
---------------------
1. **Universal Component Isolation (Gemmi):**
   Sanitizes multi-character mmCIF chain IDs into unique 1-char PDB IDs, removes alternate
   conformations, splits polypeptide chains cleanly across mid-chain excised PTMs (preventing
   spurious ~5 A peptide bonds), strips stale heterogen hydrogens, classifies heterogens into
   ``metal_ion`` / ``ptm`` / ``glycan`` / ``nucleic`` / ``organic_ligand``, and safely renames
   duplicate organic ligands (``L01``, ``L02``, ...) without colliding with existing IDs.
2. **Optional Topology Completion (PDBFixer + MSE Fallback):**
   Replaces selenomethionine (``MSE`` -> ``MET``) and reconstructs missing heavy side-chain atoms
   without fabricating missing loops. If PDBFixer is skipped or absent, built-in ``MSE`` -> ``MET``
   sanitization prevents AMBER ff14SB template failures.
3. **Organic- & Metal-Protected Explicit Hydration Shell (TIP3P):**
   Constructs a 3D solvation shell around protein atoms (2.8-3.8 A) while respecting independent
   clearance zones for organics (default 3.2 A) and metals (default 2.4 A), with multi-chain
   water partitioning (<= 9,000 HOH/chain) and slab-chunked memory protection for mega-complexes.
4. **Two-Stage Physical Co-Refinement (HanjariNebulaEngine_OS / OpenMM 8):**
   Jointly refines protein, hydration shell, covalently clustered organics/glycans, covalent
   protein-ligand links, and metals under AMBER ff14SB + TIP3P + custom graph/planarity restraints.
5. **Reassembly, Steric Water Pruning & Quality Audit (Gemmi + Kabsch):**
   Re-merges split protein segments, removes internal artificial ``OXT`` atoms, restores original
   B-factors/pLDDT scores, prunes clashing waters with distinct organic (2.6 A) vs metal (1.9 A)
   cutoffs, exports hydrated PDB, optional mmCIF, and PRODIGY-LIG-ready dry PDB, and reports
   backbone C-alpha RMSD, per-ligand shift/internal RMSD, and minimum heavy-atom contacts.

References
----------
1. Wojdyr, M. (2022). GEMMI: A library for structural biology. *Journal of Open Source Software*,
   7(73), 4200. https://doi.org/10.21105/joss.04200
2. Eastman, P. et al. (2024). OpenMM 8: Molecular Dynamics Simulation with Machine Learning
   Potentials. *J. Phys. Chem. B*, 128(1), 109-116. https://doi.org/10.1021/acs.jpcb.3c06662
3. Maier, J. A. et al. (2015). ff14SB: Improving the Accuracy of Protein Side Chain and Backbone
   Parameters from ff99SB. *J. Chem. Theory Comput.*, 11(8), 3696-3713.
   https://doi.org/10.1021/acs.jctc.5b00255
4. Jorgensen, W. L. et al. (1983). Comparison of simple potential functions for simulating liquid
   water. *J. Chem. Phys.*, 79(2), 926-935. https://doi.org/10.1063/1.445869
5. Kabsch, W. (1976). A solution for the best rotation to relate two sets of vectors.
   *Acta Crystallogr. A*, 32(5), 922-923. https://doi.org/10.1107/S0567739476001873
6. Kabsch, W. (1978). A discussion of the solution for the best rotation to relate two sets of
   vectors. *Acta Crystallogr. A*, 34(5), 827-828. https://doi.org/10.1107/S0567739478001680
7. Vangone, A. et al. (2019). Large-scale prediction of binding affinity in protein-small ligand
   complexes: the PRODIGY-LIG web server. *Bioinformatics*, 35(9), 1585-1587.
   https://doi.org/10.1093/bioinformatics/bty816
8. Williams, C. J. et al. (2018). MolProbity: More and better reference data for improved
   all-atom structure validation. *Protein Sci.*, 27(1), 293-315.
   https://doi.org/10.1002/pro.3330

Changelog Highlights
--------------------
v8.1.1 (Release Hardening):
  - Built-in MSE -> MET (SE -> SD) fallback conversion when PDBFixer is skipped or absent.
  - Collision-safe duplicate organic ligand renaming (never collides with pre-existing `L01`
    names and gracefully supports >99 ligands in 3-char PDB format).
  - Slab-chunked hydration grid construction for memory safety on giant assemblies (>2M voxels).
  - Empty water-chain cleanup after post-minimization steric water pruning.
  - Numerically hardened Kabsch improper-rotation determinant sign check.
  - Deferred Gemmi/OpenMM import validation, explicit UTF-8 file I/O, CLI `--version` and
    `--no-xray-h-adjust` options, and strict CLI parameter validation.
v8.1.0:
  - Orphan hydrogen prevention on extracted heterogens.
  - Smart multi-ligand, glycan, PTM, cofactor & nucleic classification with grouped chains.
  - Internal PTM chain-break isolation & post-refinement re-merging.
  - Multi-chain hydration scaling (>9,999 waters) and separate metal/organic water cutoffs.
  - Multi-character mmCIF chain sanitization and `--planarity-k` engine forwarding.
"""

import argparse
from collections import Counter
import datetime
import inspect
import os
import re
import string
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

_OPENMM_IMPORT_ERROR: Optional[ImportError] = None
try:
    import openmm.app as app
    import openmm.unit as unit
    from openmm import Vec3

    _OPENMM_AVAILABLE = True
except ImportError as _exc:
    _OPENMM_AVAILABLE = False
    _OPENMM_IMPORT_ERROR = _exc
    app = None  # type: ignore[assignment]
    unit = None  # type: ignore[assignment]
    Vec3 = None  # type: ignore[assignment]

_GEMMI_IMPORT_ERROR: Optional[ImportError] = None
try:
    import gemmi

    _GEMMI_AVAILABLE = True
except ImportError as _exc:
    _GEMMI_AVAILABLE = False
    _GEMMI_IMPORT_ERROR = _exc
    gemmi = None  # type: ignore[assignment]

try:
    from HanjariNebulaEngine_OS_v3 import HanjariNebulaEngine_OS
    ENGINE_VERSION = f"v{getattr(HanjariNebulaEngine_OS, 'VERSION', '3.x')}"
except ImportError:
    try:
        from HanjariNebulaEngine_OS_v2 import HanjariNebulaEngine_OS  # type: ignore[no-redef]
        ENGINE_VERSION = "v2.1-fallback"
    except ImportError:
        try:
            from HanjariNebulaEngine_OS import HanjariNebulaEngine_OS  # type: ignore[no-redef]
            ENGINE_VERSION = "v1.x-fallback"
        except ImportError:
            HanjariNebulaEngine_OS = None  # type: ignore[assignment]
            ENGINE_VERSION = "unavailable"


VERSION = "8.1.1"
__version__ = VERSION
__author__ = "Han Byeong-gu"
__email__ = "hanbyeonggu@gmail.com"
__license__ = "HanjariNebula Academic Free / Commercial Contract License"

__all__ = [
    "VERSION",
    "WATER_NAMES",
    "STD_AMINO_ACIDS",
    "PTM_RESIDUES",
    "GLYCAN_RESIDUES",
    "NUCLEIC_RESIDUES",
    "METALS_AND_IONS",
    "MAX_WATERS_PER_CHAIN",
    "is_hydrogen_atom",
    "is_water_residue",
    "is_standard_protein_residue",
    "classify_heterogen_category",
    "pick_unused_chain_id",
    "strip_residue_hydrogens",
    "kabsch_rmsd",
    "extract_ca_map",
    "extract_bfactor_map",
    "HanjariFold2CosmicDistiller_OS_v8",
    "parse_args",
    "main",
]

# ---------------------------------------------------------------------------
# Residue Classification Tables
# ---------------------------------------------------------------------------

WATER_NAMES: Set[str] = {"HOH", "WAT", "DOD", "H2O", "SOL", "TIP3"}

# Standard polypeptide residues + AMBER protonation variants + selenomethionine (converted to MET)
STD_AMINO_ACIDS: Set[str] = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN", "MSE",
}

# Common post-translationally modified residues excised & co-refined via covalent graph links
PTM_RESIDUES: Set[str] = {
    "SEP", "TPO", "PTR", "HYP", "CSO", "CME", "MLY", "KCX", "LLP", "NEP", "TYS",
    "M3L", "ALY", "PCA", "CGU", "CSD", "OCS",
}

# Canonical PDB Chemical Component Dictionary (CCD) monosaccharide residue names
GLYCAN_RESIDUES: Set[str] = {
    "NAG", "NDG", "BMA", "MAN", "GAL", "GLC", "FUC", "FUL", "SIA", "BGC", "AXY",
    "GLA", "NGA", "A2G", "XYS", "XYP", "RAM", "LAT", "SUC", "TRE",
}

# Standard DNA / RNA / modified nucleotide residue names
NUCLEIC_RESIDUES: Set[str] = {
    "A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI", "PSU",
}

# Monatomic biological/crystallographic metals and halide ions
METALS_AND_IONS: Set[str] = {
    "NA", "CL", "MG", "ZN", "CA", "K", "FE", "FE2", "FE3", "MN", "CU", "CO",
    "NI", "CD", "HG", "IOD", "I", "BR", "F", "LI", "RB", "CS", "SR", "BA",
    "AL", "PB", "RU", "PD", "AG", "PT", "AU",
}

# Maximum HOH residues assigned per water chain (strictly < 9,999 PDB 4-digit seqid limit)
MAX_WATERS_PER_CHAIN: int = 9000

# Grid point threshold above which hydration shell screening switches to slab-by-slab chunking
_HYDRATION_CHUNK_VOXEL_LIMIT: int = 2_000_000


# ---------------------------------------------------------------------------
# Structure & Geometry Helper Utilities
# ---------------------------------------------------------------------------

def is_hydrogen_atom(atom: Any) -> bool:
    """Gemmi version-safe hydrogen check (handles both boolean property and callable API)."""
    el = atom.element
    val = getattr(el, "is_hydrogen", None)
    if val is not None:
        return bool(val() if callable(val) else val)
    return el.name.strip().upper() in ("H", "D")


def is_water_residue(res: Any) -> bool:
    """Gemmi version-safe water residue check."""
    if res.name.strip().upper() in WATER_NAMES:
        return True
    val = getattr(res, "is_water", None)
    if val is not None:
        return bool(val() if callable(val) else val)
    return False


def is_standard_protein_residue(res: Any) -> bool:
    """Returns True only for standard AMBER ff14SB-compatible polypeptide residues."""
    if is_water_residue(res):
        return False
    return res.name.strip().upper() in STD_AMINO_ACIDS


def classify_heterogen_category(res_name: str, heavy_count: int) -> str:
    """
    Classifies a non-standard, non-water residue into one of five functional categories:
    ``'metal_ion'``, ``'ptm'``, ``'glycan'``, ``'nucleic'``, or ``'organic_ligand'``.
    """
    up = res_name.strip().upper()
    if heavy_count == 1 and up in METALS_AND_IONS:
        return "metal_ion"
    if up in PTM_RESIDUES:
        return "ptm"
    if up in GLYCAN_RESIDUES:
        return "glycan"
    if up in NUCLEIC_RESIDUES:
        return "nucleic"
    return "organic_ligand"


def pick_unused_chain_id(used_ids: Set[str], preferred: Optional[str] = None) -> str:
    """Selects a guaranteed single-character unused PDB chain identifier."""
    if preferred and preferred not in used_ids and len(preferred) == 1:
        return preferred
    pool = (
        list("LMNOPQRSTUVXYZWIJKHGFEDCBA")
        + list(string.digits)
        + list(string.ascii_lowercase)
    )
    for cid in pool:
        if cid not in used_ids:
            return cid
    raise RuntimeError("No available single-character chain IDs left for PDB export.")


def _allocate_unique_ligand_comp_id(used_comp_ids: Set[str], counter_start: int) -> Tuple[str, int]:
    """
    Allocates a unique 3-character PDB residue name (`L01`..`L99`, then `X00`..`XZZ`) that never
    collides with existing residue names in the input structure.
    """
    alphabet = string.digits + string.ascii_uppercase
    counter = counter_start
    while True:
        if counter <= 99:
            candidate = f"L{counter:02d}"
        else:
            offset = counter - 100
            if offset >= 36 * 36:
                raise RuntimeError("Exhausted unique 3-character ligand residue names.")
            candidate = f"X{alphabet[offset // 36]}{alphabet[offset % 36]}"
        counter += 1
        if candidate not in used_comp_ids:
            used_comp_ids.add(candidate)
            return candidate, counter


def strip_residue_hydrogens(gemmi_res: Any) -> None:
    """Removes stale input hydrogen atoms in-place from a cloned heterogen Gemmi residue."""
    for idx in range(len(gemmi_res) - 1, -1, -1):
        if is_hydrogen_atom(gemmi_res[idx]):
            del gemmi_res[idx]


def _convert_mse_to_met_in_structure(gemmi_st: Any) -> int:
    """
    Converts selenomethionine (`MSE`) residues to canonical methionine (`MET`, atom `SE` -> `SD`)
    in-place. Used as a built-in fallback whenever PDBFixer is skipped or unavailable so AMBER
    ff14SB never fails on X-ray selenomethionine structures.
    """
    converted = 0
    if len(gemmi_st) == 0:
        return 0
    for chain in gemmi_st[0]:
        for res in chain:
            if res.name.strip().upper() == "MSE":
                res.name = "MET"
                for atom in res:
                    if atom.name.strip().upper() == "SE" or atom.element.name.strip().upper() == "SE":
                        atom.name = "SD"
                        atom.element = gemmi.Element("S")
                converted += 1
    return converted


def kabsch_rmsd(
    coords_p: Sequence[Sequence[float]],
    coords_q: Sequence[Sequence[float]],
) -> Tuple[Optional[float], Optional[float]]:
    """
    Computes both unaligned (in-frame) and Kabsch-aligned RMSD (in Angstroms) between two
    corresponded 3D point sets of shape ``(N, 3)``.

    Uses Singular Value Decomposition (SVD) of the cross-covariance matrix with proper-rotation
    chirality enforcement (det(R) = +1) following Kabsch (1976, 1978).

    Parameters
    ----------
    coords_p, coords_q : array-like of shape (N, 3)
        Reference and target Cartesian coordinate arrays in Angstroms.

    Returns
    -------
    tuple of (float or None, float or None)
        ``(unaligned_rmsd, aligned_rmsd)`` in Angstroms, or ``(None, None)`` if inputs are empty
        or have mismatched shapes.

    References
    ----------
    - Kabsch, W. (1976). *Acta Crystallogr. A*, 32(5), 922-923.
      DOI: 10.1107/S0567739476001873
    - Kabsch, W. (1978). *Acta Crystallogr. A*, 34(5), 827-828.
      DOI: 10.1107/S0567739478001680
    """
    p = np.asarray(coords_p, dtype=np.float64)
    q = np.asarray(coords_q, dtype=np.float64)
    if p.ndim != 2 or q.ndim != 2 or len(p) == 0 or p.shape != q.shape or p.shape[1] != 3:
        return None, None

    unaligned = float(np.sqrt(np.mean(np.sum((p - q) ** 2, axis=1))))

    p_centered = p - p.mean(axis=0)
    q_centered = q - q.mean(axis=0)
    cov = p_centered.T @ q_centered
    v, _, wt = np.linalg.svd(cov)
    # Enforce strictly proper rotation det(R) = +1 (avoids np.sign(0.0) == 0.0 edge case)
    d = -1.0 if float(np.linalg.det(wt.T @ v.T)) < 0.0 else 1.0
    diag = np.diag([1.0, 1.0, d])
    rot = wt.T @ diag @ v.T
    p_aligned = p_centered @ rot.T
    aligned = float(np.sqrt(np.mean(np.sum((p_aligned - q_centered) ** 2, axis=1))))
    return unaligned, aligned


def extract_ca_map(structure: Any) -> Dict[Tuple[str, str], np.ndarray]:
    """Extracts ``{(chain_name, seqid_str): np.ndarray([x, y, z])}`` for protein C-alpha atoms."""
    ca_map: Dict[Tuple[str, str], np.ndarray] = {}
    if len(structure) == 0:
        return ca_map
    for chain in structure[0]:
        for res in chain:
            if not is_standard_protein_residue(res):
                continue
            ca = res.find_atom("CA", "*")
            if ca is not None:
                key = (chain.name, str(res.seqid))
                ca_map[key] = np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64)
    return ca_map


def extract_bfactor_map(structure: Any) -> Dict[Tuple[str, str, str], float]:
    """Extracts original positive B-factors (e.g., AI pLDDT scores) by ``(chain, seqid, atom)``."""
    b_map: Dict[Tuple[str, str, str], float] = {}
    if len(structure) == 0:
        return b_map
    for chain in structure[0]:
        for res in chain:
            if is_water_residue(res):
                continue
            seq_key = str(res.seqid)
            for atom in res:
                if atom.b_iso > 0.0:
                    b_map[(chain.name, seq_key, atom.name.strip())] = float(atom.b_iso)
    return b_map


# ---------------------------------------------------------------------------
# Main Pipeline Orchestrator
# ---------------------------------------------------------------------------

class HanjariFold2CosmicDistiller_OS_v8:
    """
    End-to-end macromolecular hydration, universal heterogen isolation, OpenMM physical
    co-refinement, reassembly, and Gemmi quality auditing orchestrator.

    Parameters
    ----------
    input_path : str
        Path to input structure file (``.pdb``, ``.cif``, or ``.mmcif``).
    output_dir : str, optional
        Output directory. Defaults to a timestamped ``HF2_UNIVERSAL_OS_YYYYMMDD_HHMMSS`` folder.
    max_iterations : int, default=450
        Stage 2 L-BFGS maximum iterations.
    stage1_iterations : int, default=150
        Stage 1 heavy-atom-locked L-BFGS maximum iterations.
    tolerance : float, default=15.0
        L-BFGS convergence tolerance in ``kJ/(mol*nm)``.
    restraint_k : float, default=60.0
        Bulk side-chain restraint constant in ``kJ/(mol*nm^2)``.
    backbone_restraint_k : float, default=300.0
        Backbone heavy-atom restraint constant in ``kJ/(mol*nm^2)``.
    pocket_restraint_k : float, default=180.0
        Binding-pocket side-chain restraint constant in ``kJ/(mol*nm^2)``.
    ligand_restraint_k : float, default=120.0
        Flexible organic heavy-atom restraint constant in ``kJ/(mol*nm^2)``.
    metal_restraint_k : float, default=800.0
        Metal/ion positional restraint constant in ``kJ/(mol*nm^2)``.
    planarity_k : float, default=300000.0
        Scale-invariant out-of-plane planarity constant in ``kJ/(mol*nm^2)``.
    ligand_mode : {'flexible', 'frozen'}, default='flexible'
        Ligand co-refinement mode.
    rename_duplicates : bool, default=True
        Auto-rename duplicate generic organic ligands to collision-safe ``L01``, ``L02``, ...
    pocket_radius : float, default=4.5
        Binding-pocket shielding radius around organics/metals in Angstroms.
    water_spacing : float, default=4.5
        Cubic hydration grid spacing in Angstroms (must be > 0).
    pre_water_organic_clearance : float, default=3.2
        Pre-minimization exclusion radius around organic heavy atoms in Angstroms.
    pre_water_metal_clearance : float, default=2.4
        Pre-minimization exclusion radius around metal ions in Angstroms.
    post_water_o_cutoff : float, default=2.6
        Post-minimization water O-to-organic heavy-atom clash cutoff in Angstroms.
    post_water_h_cutoff : float, default=2.0
        Post-minimization water H-to-organic heavy-atom clash cutoff in Angstroms.
    metal_water_o_cutoff : float, default=1.9
        Post-minimization water O-to-metal clash cutoff in Angstroms (preserves coordinating HOH).
    metal_water_h_cutoff : float, default=1.5
        Post-minimization water H-to-metal clash cutoff in Angstroms.
    ligand_chain : str, default='auto'
        Preferred single-character chain ID for the first standalone organic ligand.
    platform_name : {'auto', 'CUDA', 'OpenCL', 'CPU'}, default='auto'
        OpenMM compute platform selection.
    export_dry : bool, default=True
        Export water-free ``distilled_final_dry.pdb`` ready for PRODIGY / PRODIGY-LIG.
    export_cif : bool, default=False
        Also export mmCIF format ``distilled_final.cif``.
    keep_temp : bool, default=False
        Retain intermediate temporary PDB/CIF files inside ``output_dir``.
    skip_pdbfixer : bool, default=False
        Skip PDBFixer topology repair (falls back to built-in ``MSE`` -> ``MET`` sanitization).
    adjust_hydrogens_for_xray : bool, default=True
        Rescale X-H bond vectors to X-ray electron-cloud lengths (Phenix / MolProbity standard).
    """

    def __init__(
        self,
        input_path: str,
        output_dir: Optional[str] = None,
        max_iterations: int = 450,
        stage1_iterations: int = 150,
        tolerance: float = 15.0,
        restraint_k: float = 60.0,
        backbone_restraint_k: float = 300.0,
        pocket_restraint_k: float = 180.0,
        ligand_restraint_k: float = 120.0,
        metal_restraint_k: float = 800.0,
        planarity_k: float = 300000.0,
        ligand_mode: str = "flexible",
        rename_duplicates: bool = True,
        pocket_radius: float = 4.5,
        water_spacing: float = 4.5,
        pre_water_organic_clearance: float = 3.2,
        pre_water_metal_clearance: float = 2.4,
        post_water_o_cutoff: float = 2.6,
        post_water_h_cutoff: float = 2.0,
        metal_water_o_cutoff: float = 1.9,
        metal_water_h_cutoff: float = 1.5,
        ligand_chain: str = "auto",
        platform_name: str = "auto",
        export_dry: bool = True,
        export_cif: bool = False,
        keep_temp: bool = False,
        skip_pdbfixer: bool = False,
        adjust_hydrogens_for_xray: bool = True,
    ) -> None:
        if water_spacing <= 0.0:
            raise ValueError(f"water_spacing must be > 0, got {water_spacing!r}")
        if max_iterations < 0 or stage1_iterations < 0:
            raise ValueError("max_iterations and stage1_iterations must be >= 0.")
        if tolerance <= 0.0:
            raise ValueError(f"tolerance must be > 0, got {tolerance!r}")
        if pocket_radius < 0.0:
            raise ValueError(f"pocket_radius must be >= 0, got {pocket_radius!r}")

        self.input_path = os.path.abspath(input_path)
        if output_dir:
            self.output_dir = os.path.abspath(output_dir)
        else:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = os.path.abspath(f"HF2_UNIVERSAL_OS_{ts}")
        os.makedirs(self.output_dir, exist_ok=True)

        self.max_iterations = int(max_iterations)
        self.stage1_iterations = int(stage1_iterations)
        self.tolerance = float(tolerance)
        self.restraint_k = float(restraint_k)
        self.backbone_restraint_k = float(backbone_restraint_k)
        self.pocket_restraint_k = float(pocket_restraint_k)
        self.ligand_restraint_k = float(ligand_restraint_k)
        self.metal_restraint_k = float(metal_restraint_k)
        self.planarity_k = float(planarity_k)
        self.ligand_mode = str(ligand_mode).strip().lower()
        self.rename_duplicates = bool(rename_duplicates)
        self.pocket_radius = float(pocket_radius)
        self.water_spacing = float(water_spacing)
        self.pre_water_organic_clearance = float(pre_water_organic_clearance)
        self.pre_water_metal_clearance = float(pre_water_metal_clearance)
        self.post_water_o_cutoff = float(post_water_o_cutoff)
        self.post_water_h_cutoff = float(post_water_h_cutoff)
        self.metal_water_o_cutoff = float(metal_water_o_cutoff)
        self.metal_water_h_cutoff = float(metal_water_h_cutoff)
        self.ligand_chain = str(ligand_chain)
        self.platform_name = str(platform_name)
        self.export_dry = bool(export_dry)
        self.export_cif = bool(export_cif)
        self.keep_temp = bool(keep_temp)
        self.skip_pdbfixer = bool(skip_pdbfixer)
        self.adjust_hydrogens_for_xray = bool(adjust_hydrogens_for_xray)

    @staticmethod
    def _ensure_runtime_dependencies() -> None:
        """Verifies that Gemmi, OpenMM, and HanjariNebulaEngine_OS are importable."""
        if not _GEMMI_AVAILABLE:
            raise ImportError(
                "Gemmi library is required. Install it with: `pip install gemmi`"
            ) from _GEMMI_IMPORT_ERROR
        if not _OPENMM_AVAILABLE:
            raise ImportError(
                "OpenMM library is required. Install it with: `conda install -c conda-forge openmm`"
            ) from _OPENMM_IMPORT_ERROR
        if HanjariNebulaEngine_OS is None:
            raise ImportError(
                "HanjariNebulaEngine_OS_v3.py could not be imported. Ensure it resides in the "
                "same directory or on PYTHONPATH."
            )

    def log(self, msg: str) -> None:
        print(f'[{datetime.datetime.now().strftime("%H:%M:%S")}] {msg}')

    def parse_and_isolate_all_components(self, input_path: str) -> Tuple[Any, ...]:
        """
        Gemmi-native Universal Organic & Multi-Ligand Parser:
          - Sanitizes multi-character mmCIF chain IDs cleanly for strict PDB export
          - Isolates standard protein segments (splitting cleanly at mid-chain PTM breaks)
          - Extracts organic ligands, glycans, PTMs, nucleic acids, and monatomic metals/ions
          - Strips stale input hydrogens from extracted heterogens
          - Auto-renames duplicate ``organic_ligand`` names (``L01``, ``L02``, ...) with
            collision protection while preserving canonical names for glycans, PTMs, and nucleics
        """
        self.log(
            "🔍 [Universal Organic Parser] Scanning proteins, multi-ligands, glycans, PTMs & metals..."
        )
        if not os.path.isfile(input_path):
            raise FileNotFoundError(f"Input structure file not found: {input_path}")

        st = gemmi.read_structure(input_path)
        if len(st) > 1:
            self.log(
                f"  ℹ️  [Multi-Model Input] Detected {len(st)} models; refining Model 1 only."
            )
        st.remove_alternative_conformations()

        # Sanitize multi-character chain IDs (e.g., mmCIF AA, AB) into unique 1-char PDB IDs
        used_sanitized_ids: Set[str] = set()
        if len(st) > 0:
            for chain in st[0]:
                orig_name = chain.name.strip()
                if len(orig_name) == 1 and orig_name not in used_sanitized_ids:
                    used_sanitized_ids.add(orig_name)
                else:
                    new_id = pick_unused_chain_id(used_sanitized_ids)
                    used_sanitized_ids.add(new_id)
                    self.log(
                        f"  🔤 [Chain Sanitizer] Remapped chain '{orig_name}' -> '{new_id}' "
                        f"for PDB compatibility."
                    )
                    chain.name = new_id

        orig_ca_map = extract_ca_map(st)
        orig_bfactor_map = extract_bfactor_map(st)

        # Pass 1: Count duplicate generic organic_ligand names & track all existing residue names
        organic_lig_counts: Counter = Counter()
        existing_comp_ids: Set[str] = set()
        if len(st) > 0:
            for chain in st[0]:
                for res in chain:
                    if is_water_residue(res) or is_standard_protein_residue(res):
                        continue
                    rname = res.name.strip().upper()
                    if not rname:
                        continue
                    existing_comp_ids.add(rname)
                    heavy_cnt = sum(1 for a in res if not is_hydrogen_atom(a))
                    if (
                        heavy_cnt > 0
                        and classify_heterogen_category(rname, heavy_cnt) == "organic_ligand"
                    ):
                        organic_lig_counts[rname] += 1

        prot_st = gemmi.Structure()
        prot_st.name = st.name
        prot_st.cell = st.cell
        prot_st.spacegroup_hm = st.spacegroup_hm
        prot_model = prot_st.add_model(gemmi.Model("1"))

        organic_instances: List[Dict[str, Any]] = []
        metal_ions: List[Dict[str, Any]] = []
        prot_chain_ids: Set[str] = set()
        temp_seg_to_orig_chain: Dict[str, str] = {}
        internal_c_break_keys: Set[Tuple[str, str]] = set()
        prot_res_count = 0
        skipped_old_waters = 0
        nucleic_count = 0
        dup_counter = 1
        used_comp_ids: Set[str] = set(existing_comp_ids)

        if len(st) > 0:
            all_input_chain_ids = {c.name for c in st[0]}
            reserved_seg_ids = set(all_input_chain_ids)

            for chain in st[0]:
                # Split protein into contiguous segments whenever an internal PTM/heterogen intervenes
                segments: List[List[Any]] = []
                current_seg: List[Any] = []

                for res in chain:
                    if is_water_residue(res):
                        skipped_old_waters += 1
                        continue
                    if is_standard_protein_residue(res):
                        current_seg.append(res)
                        continue

                    # Non-protein residue encountered -> terminate current contiguous protein segment
                    if current_seg:
                        segments.append(current_seg)
                        current_seg = []

                    orig_rname = res.name.strip().upper()
                    if not orig_rname:
                        continue

                    cloned_res = res.clone()
                    strip_residue_hydrogens(cloned_res)

                    heavy_atoms: List[Dict[str, Any]] = []
                    for atom in cloned_res:
                        el_sym = atom.element.name.strip().upper()
                        if not el_sym or el_sym == "X":
                            m_el = re.match(r"^[0-9]*([A-Za-z]+)", atom.name.strip())
                            el_sym = m_el.group(1).upper() if m_el else "C"
                        heavy_atoms.append({
                            "name": atom.name.strip(),
                            "el": el_sym,
                            "xyz": np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64),
                        })

                    if not heavy_atoms:
                        continue

                    category = classify_heterogen_category(orig_rname, len(heavy_atoms))

                    if category == "metal_ion":
                        metal_rec = {
                            "orig_chain": chain.name,
                            "resname": orig_rname,
                            "seqid": str(res.seqid),
                            "el": heavy_atoms[0]["el"],
                            "xyz": heavy_atoms[0]["xyz"].copy(),
                            "gemmi_res": cloned_res,
                        }
                        metal_ions.append(metal_rec)
                        self.log(
                            f"  ⚡ [Metal/Ion Detected]: Chain={chain.name}, Res={orig_rname}, "
                            f"Pos=({metal_rec['xyz'][0]:.2f}, {metal_rec['xyz'][1]:.2f}, "
                            f"{metal_rec['xyz'][2]:.2f})"
                        )
                        continue

                    if category == "nucleic":
                        nucleic_count += 1

                    # Collision-safe auto-rename for duplicate organic_ligand names or >3-char CCD IDs
                    # (canonical glycan, PTM, and nucleic names are always preserved)
                    if (
                        self.rename_duplicates
                        and category == "organic_ligand"
                        and (organic_lig_counts[orig_rname] > 1 or len(orig_rname) > 3)
                    ):
                        comp_id, dup_counter = _allocate_unique_ligand_comp_id(
                            used_comp_ids, dup_counter
                        )
                        cloned_res.name = comp_id
                        self.log(
                            f"  🏷️  [Multi-Ligand Auto-Rename]: Chain={chain.name} "
                            f"[{orig_rname}] -> [{comp_id}] ({category})"
                        )
                    elif len(orig_rname) > 3:
                        comp_id = orig_rname[:3]
                        cloned_res.name = comp_id
                    else:
                        comp_id = orig_rname

                    organic_instances.append({
                        "orig_chain": chain.name,
                        "orig_resname": orig_rname,
                        "orig_seqid": str(res.seqid),
                        "comp_id": comp_id,
                        "category": category,
                        "atoms": heavy_atoms,
                        "gemmi_res": cloned_res,
                    })

                if current_seg:
                    segments.append(current_seg)

                if segments:
                    for seg_idx, seg_residues in enumerate(segments):
                        if seg_idx == 0:
                            seg_cid = chain.name
                        else:
                            seg_cid = pick_unused_chain_id(reserved_seg_ids)
                            reserved_seg_ids.add(seg_cid)
                            temp_seg_to_orig_chain[seg_cid] = chain.name
                            prev_last_res = segments[seg_idx - 1][-1]
                            internal_c_break_keys.add((chain.name, str(prev_last_res.seqid)))
                            self.log(
                                f"  ✂️  [PTM/Gap Guard] Isolated internal break in Chain {chain.name} "
                                f"after {prev_last_res.name}{prev_last_res.seqid} "
                                f"(temp segment '{seg_cid}')."
                            )

                        new_chain = prot_model.add_chain(gemmi.Chain(seg_cid))
                        prot_chain_ids.add(seg_cid)
                        for res in seg_residues:
                            added_res = new_chain.add_residue(res)
                            added_res.het_flag = "A"
                            prot_res_count += 1

        if nucleic_count > 0:
            self.log(
                f"  ⚠️  [Nucleic Notice] Detected {nucleic_count} DNA/RNA nucleotide residue(s). "
                f"Co-refining via unified covalent graph restraints (ff14SB protein-centric mode)."
            )

        serial = 1
        for chain in prot_st[0]:
            for res in chain:
                for atom in res:
                    atom.serial = serial
                    serial += 1

        protein_pdb_path = os.path.join(self.output_dir, "protein_only.pdb")
        prot_st.write_pdb(protein_pdb_path)

        total_org_heavy = sum(len(inst["atoms"]) for inst in organic_instances)
        self.log(
            f"✅ [Universal Isolation Complete]: {prot_res_count} protein residues "
            f"({len(prot_chain_ids)} segment/chain(s)), {len(organic_instances)} "
            f"organic/glycan/PTM/nucleic instance(s) ({total_org_heavy} heavy atoms), "
            f"{len(metal_ions)} metal/ion(s), discarded {skipped_old_waters} stale HOH."
        )
        return (
            protein_pdb_path,
            organic_instances,
            metal_ions,
            prot_chain_ids,
            temp_seg_to_orig_chain,
            internal_c_break_keys,
            orig_ca_map,
            orig_bfactor_map,
        )

    def build_hydration_shell(
        self,
        protein_coords_ang: np.ndarray,
        organic_instances: Sequence[Dict[str, Any]],
        metal_ions: Sequence[Dict[str, Any]],
    ) -> np.ndarray:
        """
        Builds a 3D explicit TIP3P hydration grid around protein atoms (2.8 - 3.8 A) while strictly
        protecting organic ligands/glycans/PTMs (``pre_water_organic_clearance``) and metals
        (``pre_water_metal_clearance``). Automatically switches to slab-chunked screening when the
        bounding-box voxel count exceeds 2M points to guarantee bounded memory on mega-complexes.
        """
        if len(protein_coords_ang) == 0:
            return np.zeros((0, 3), dtype=np.float64)

        self.log(
            f"💧 [CosmicDistiller] Constructing organic/metal-protected hydration grid "
            f"(Spacing: {self.water_spacing:.1f} Å)..."
        )
        min_c = np.min(protein_coords_ang, axis=0) - 4.0
        max_c = np.max(protein_coords_ang, axis=0) + 4.0

        grid_x = np.arange(min_c[0], max_c[0], self.water_spacing)
        grid_y = np.arange(min_c[1], max_c[1], self.water_spacing)
        grid_z = np.arange(min_c[2], max_c[2], self.water_spacing)

        prot_tree = cKDTree(protein_coords_ang)
        total_voxels = len(grid_x) * len(grid_y) * len(grid_z)

        if total_voxels == 0:
            return np.zeros((0, 3), dtype=np.float64)

        if total_voxels <= _HYDRATION_CHUNK_VOXEL_LIMIT:
            gx, gy, gz = np.meshgrid(grid_x, grid_y, grid_z, indexing="ij")
            grid_points = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3)
            prot_dists, _ = prot_tree.query(grid_points, k=1)
            valid_mask = (prot_dists > 2.8) & (prot_dists < 3.8)
            candidate_waters = grid_points[valid_mask]
        else:
            # Memory-safe slab-by-slab screening along X for giant macromolecular assemblies
            yz_gy, yz_gz = np.meshgrid(grid_y, grid_z, indexing="ij")
            yz_pts = np.stack((yz_gy, yz_gz), axis=-1).reshape(-1, 2)
            slabs: List[np.ndarray] = []
            for x_val in grid_x:
                slab_pts = np.column_stack((np.full(len(yz_pts), x_val, dtype=np.float64), yz_pts))
                d_slab, _ = prot_tree.query(slab_pts, k=1)
                mask = (d_slab > 2.8) & (d_slab < 3.8)
                if np.any(mask):
                    slabs.append(slab_pts[mask])
            candidate_waters = (
                np.vstack(slabs) if slabs else np.zeros((0, 3), dtype=np.float64)
            )

        pre_excluded = 0
        org_xyz = [a["xyz"] for inst in organic_instances for a in inst["atoms"]]
        if org_xyz and len(candidate_waters) > 0:
            org_tree = cKDTree(np.array(org_xyz, dtype=np.float64))
            org_dists, _ = org_tree.query(candidate_waters, k=1)
            safe_mask = org_dists >= self.pre_water_organic_clearance
            pre_excluded += int(np.sum(~safe_mask))
            candidate_waters = candidate_waters[safe_mask]

        metal_xyz = [m["xyz"] for m in metal_ions]
        if metal_xyz and len(candidate_waters) > 0:
            met_tree = cKDTree(np.array(metal_xyz, dtype=np.float64))
            met_dists, _ = met_tree.query(candidate_waters, k=1)
            safe_mask = met_dists >= self.pre_water_metal_clearance
            pre_excluded += int(np.sum(~safe_mask))
            candidate_waters = candidate_waters[safe_mask]

        self.log(
            f"💧 [Hydration Grid]: Placed {len(candidate_waters)} waters "
            f"(pre-excluded {pre_excluded} organic/metal-interfering grid points)."
        )
        return candidate_waters

    def postprocess_and_merge_all(
        self,
        refined_cif_path: str,
        organic_instances: Sequence[Dict[str, Any]],
        metal_ions: Sequence[Dict[str, Any]],
        temp_seg_to_orig_chain: Dict[str, str],
        internal_c_break_keys: Set[Tuple[str, str]],
        orig_bfactor_map: Dict[Tuple[str, str, str], float],
        final_pdb_path: str,
        dry_pdb_path: Optional[str] = None,
        final_cif_path: Optional[str] = None,
    ) -> Tuple[int, List[Tuple[str, str, Optional[float], Optional[float]]]]:
        """
        Reassembles the refined complex into publication-ready PDB/mmCIF files:
          1. Restores split protein segments (mid-chain PTM breaks) and removes artificial OXT atoms.
          2. Restores original B-factors / AI pLDDT confidence scores.
          3. Writes co-refined organic & metal coordinates (``refined_xyz_ang``) back into Gemmi.
          4. Prunes clashing mobile waters using separate organic (2.6 A) vs metal (1.9 A) cutoffs
             and removes any emptied water chains.
          5. Assigns clean non-colliding chain IDs (dedicated per small ligand; grouped for
             glycans, PTMs, nucleic acids, and metals).
          6. Exports hydrated PDB, optional mmCIF, and PRODIGY-LIG-ready dry PDB.
        """
        st = gemmi.read_structure(refined_cif_path)
        model = st[0]

        # Re-merge temporary split protein segments back into original chains
        if temp_seg_to_orig_chain:
            chain_by_name = {c.name: c for c in model}
            to_delete_indices = []
            for c_idx, chain in enumerate(model):
                if chain.name in temp_seg_to_orig_chain:
                    orig_cid = temp_seg_to_orig_chain[chain.name]
                    target_chain = chain_by_name.get(orig_cid)
                    if target_chain is not None:
                        for res in chain:
                            target_chain.add_residue(res)
                        to_delete_indices.append(c_idx)
            for c_idx in reversed(to_delete_indices):
                del model[c_idx]

        # Strip artificial OXT atoms added at internal PTM break sites & restore B-factors/pLDDT
        for chain in model:
            for res in chain:
                is_wat = is_water_residue(res)
                res.het_flag = "H" if is_wat else "A"
                seq_key = str(res.seqid)
                if not is_wat and (chain.name, seq_key) in internal_c_break_keys:
                    for idx in range(len(res) - 1, -1, -1):
                        if res[idx].name.strip() == "OXT":
                            del res[idx]
                for atom in res:
                    atom.occ = 1.0
                    if is_wat:
                        atom.b_iso = 20.0
                    else:
                        orig_b = orig_bfactor_map.get((chain.name, seq_key, atom.name.strip()))
                        atom.b_iso = orig_b if (orig_b is not None and orig_b > 0.0) else 20.0

        # Apply refined coordinates back to cloned Gemmi organic residues
        final_org_coords: List[List[float]] = []
        ligand_rmsd_report: List[Tuple[str, str, Optional[float], Optional[float]]] = []
        for inst in organic_instances:
            gres = inst["gemmi_res"]
            orig_atoms = inst["atoms"]
            ref_xyz_list = inst.get("refined_xyz_ang", None)

            heavy_idx = 0
            orig_pts = []
            new_pts = []
            for atom in gres:
                if is_hydrogen_atom(atom):
                    continue
                if ref_xyz_list is not None and heavy_idx < len(ref_xyz_list):
                    nx, ny, nz = ref_xyz_list[heavy_idx]
                    atom.pos = gemmi.Position(float(nx), float(ny), float(nz))
                    orig_pts.append(orig_atoms[heavy_idx]["xyz"])
                    new_pts.append([nx, ny, nz])
                    final_org_coords.append([nx, ny, nz])
                else:
                    final_org_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                heavy_idx += 1

            if orig_pts and new_pts:
                unaligned_r, aligned_r = kabsch_rmsd(orig_pts, new_pts)
                ligand_rmsd_report.append((inst["comp_id"], inst["category"], unaligned_r, aligned_r))

        final_metal_coords: List[List[float]] = []
        for m_rec in metal_ions:
            gres = m_rec["gemmi_res"]
            ref_xyz = m_rec.get("refined_xyz_ang", m_rec["xyz"])
            for atom in gres:
                if not is_hydrogen_atom(atom):
                    atom.pos = gemmi.Position(float(ref_xyz[0]), float(ref_xyz[1]), float(ref_xyz[2]))
                    final_metal_coords.append(
                        [float(ref_xyz[0]), float(ref_xyz[1]), float(ref_xyz[2])]
                    )
                    break

        # Prune clashing waters with separate cutoffs for organics (2.6 A) vs metals (1.9 A)
        pruned_waters = 0
        org_tree = (
            cKDTree(np.array(final_org_coords, dtype=np.float64)) if final_org_coords else None
        )
        met_tree = (
            cKDTree(np.array(final_metal_coords, dtype=np.float64)) if final_metal_coords else None
        )

        if org_tree is not None or met_tree is not None:
            empty_water_chain_idxs = []
            for c_idx, chain in enumerate(model):
                bad_indices = []
                for idx, res in enumerate(chain):
                    if not is_water_residue(res):
                        continue
                    clashes = False
                    for atom in res:
                        xyz = [atom.pos.x, atom.pos.y, atom.pos.z]
                        is_h = is_hydrogen_atom(atom)
                        if org_tree is not None:
                            d_org, _ = org_tree.query(xyz, k=1)
                            if d_org < (
                                self.post_water_h_cutoff if is_h else self.post_water_o_cutoff
                            ):
                                clashes = True
                                break
                        if met_tree is not None:
                            d_met, _ = met_tree.query(xyz, k=1)
                            if d_met < (
                                self.metal_water_h_cutoff if is_h else self.metal_water_o_cutoff
                            ):
                                clashes = True
                                break
                    if clashes:
                        bad_indices.append(idx)
                for idx in reversed(bad_indices):
                    del chain[idx]
                    pruned_waters += 1
                if len(chain) == 0:
                    empty_water_chain_idxs.append(c_idx)
            for c_idx in reversed(empty_water_chain_idxs):
                del model[c_idx]

        if pruned_waters > 0:
            self.log(
                f"🧼 [Steric Guard] Pruned {pruned_waters} mobile HOH molecule(s) colliding "
                f"with refined organics/metals."
            )

        # Clean chain reassembly:
        # - Standalone organic_ligands get dedicated non-colliding chain IDs (PRODIGY-LIG friendly)
        # - Glycans, PTMs, and nucleic acids share clean category chains with sequential seqids
        used_chain_ids = {chain.name for chain in model}
        assigned_chains: List[Tuple[str, str]] = []

        small_ligs = [inst for inst in organic_instances if inst["category"] == "organic_ligand"]
        grouped_cats = ["glycan", "ptm", "nucleic"]
        cat_pref_chain = {"glycan": "G", "ptm": "P", "nucleic": "N"}

        for idx_inst, inst in enumerate(small_ligs):
            orig_cid = inst["orig_chain"]
            if (
                self.ligand_chain.lower() != "auto"
                and idx_inst == 0
                and len(self.ligand_chain) == 1
                and self.ligand_chain not in used_chain_ids
            ):
                target_cid = self.ligand_chain
            elif (
                len(small_ligs) == 1
                and orig_cid
                and len(orig_cid) == 1
                and orig_cid not in used_chain_ids
            ):
                target_cid = orig_cid
            else:
                preferred = "L" if "L" not in used_chain_ids else None
                target_cid = pick_unused_chain_id(used_chain_ids, preferred=preferred)

            used_chain_ids.add(target_cid)
            assigned_chains.append((f"{orig_cid}:{inst['comp_id']}", target_cid))
            new_chain = model.add_chain(gemmi.Chain(target_cid))
            added = new_chain.add_residue(inst["gemmi_res"])
            added.het_flag = "H"
            added.seqid = gemmi.SeqId(1, " ")
            for atom in added:
                atom.occ = 1.0 if atom.occ <= 0.0 else atom.occ
                if atom.b_iso <= 0.0:
                    atom.b_iso = 20.0

        for cat in grouped_cats:
            cat_insts = [inst for inst in organic_instances if inst["category"] == cat]
            if not cat_insts:
                continue
            cat_cid = pick_unused_chain_id(used_chain_ids, preferred=cat_pref_chain[cat])
            used_chain_ids.add(cat_cid)
            cat_chain = model.add_chain(gemmi.Chain(cat_cid))
            for r_idx, inst in enumerate(cat_insts, start=1):
                added = cat_chain.add_residue(inst["gemmi_res"])
                added.het_flag = "H"
                added.seqid = gemmi.SeqId(r_idx, " ")
                for atom in added:
                    atom.occ = 1.0 if atom.occ <= 0.0 else atom.occ
                    if atom.b_iso <= 0.0:
                        atom.b_iso = 20.0
            assigned_chains.append((f"{cat.upper()}({len(cat_insts)})", cat_cid))

        if metal_ions:
            metal_cid = pick_unused_chain_id(used_chain_ids, preferred="M")
            used_chain_ids.add(metal_cid)
            metal_chain = model.add_chain(gemmi.Chain(metal_cid))
            for m_idx, m_rec in enumerate(metal_ions, start=1):
                added = metal_chain.add_residue(m_rec["gemmi_res"])
                added.het_flag = "H"
                added.seqid = gemmi.SeqId(m_idx, " ")
                for atom in added:
                    atom.occ = 1.0
                    if atom.b_iso <= 0.0:
                        atom.b_iso = 20.0
            assigned_chains.append((f"Metals({len(metal_ions)})", metal_cid))

        if assigned_chains:
            mapping_str = ", ".join(f"{src}->{dst}" for src, dst in assigned_chains)
            self.log(f"🔗 [Component Reassembly] Assigned clean chain ID(s): {mapping_str}")

        serial = 1
        for chain in model:
            for res in chain:
                for atom in res:
                    atom.serial = serial
                    serial += 1

        st.write_pdb(final_pdb_path)

        if final_cif_path:
            st.make_mmcif_document().write_file(final_cif_path)

        if dry_pdb_path:
            dry_st = st.clone()
            dry_model = dry_st[0]
            empty_chains = []
            for c_idx, chain in enumerate(dry_model):
                wat_indices = [
                    r_idx for r_idx, res in enumerate(chain) if is_water_residue(res)
                ]
                for r_idx in reversed(wat_indices):
                    del chain[r_idx]
                if len(chain) == 0:
                    empty_chains.append(c_idx)
            for c_idx in reversed(empty_chains):
                del dry_model[c_idx]

            serial = 1
            for chain in dry_model:
                for res in chain:
                    for atom in res:
                        atom.serial = serial
                        serial += 1
            dry_st.write_pdb(dry_pdb_path)

        return pruned_waters, ligand_rmsd_report

    def run_gemmi_validation(
        self,
        pdb_path: str,
        orig_ca_map: Dict[Tuple[str, str], np.ndarray],
        pruned_waters: int = 0,
        ligand_rmsd_report: Optional[
            Sequence[Tuple[str, str, Optional[float], Optional[float]]]
        ] = None,
    ) -> None:
        """Comprehensive structural, Kabsch RMSD, ligand-shift, and steric audit using Gemmi."""
        self.log("📊 [Result Validation] Launching Gemmi Universal Quality & Steric Audit...")
        try:
            st = gemmi.read_structure(pdb_path)
            model = st[0]

            prot_chains: Set[str] = set()
            wat_chains: Set[str] = set()
            het_chains: Set[str] = set()
            protein_res_count = 0
            water_count = 0
            het_summary: Dict[str, int] = {}
            total_atoms = 0

            prot_heavy_coords: List[List[float]] = []
            wat_o_coords: List[List[float]] = []
            org_heavy_coords: List[List[float]] = []
            metal_coords: List[List[float]] = []

            for chain in model:
                for res in chain:
                    total_atoms += len(res)
                    name = res.name.strip().upper()
                    if is_water_residue(res):
                        water_count += 1
                        wat_chains.add(chain.name)
                        for atom in res:
                            if not is_hydrogen_atom(atom):
                                wat_o_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                    elif is_standard_protein_residue(res):
                        protein_res_count += 1
                        prot_chains.add(chain.name)
                        for atom in res:
                            if not is_hydrogen_atom(atom):
                                prot_heavy_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                    else:
                        het_chains.add(chain.name)
                        het_summary[name] = het_summary.get(name, 0) + 1
                        heavy_pts = [
                            [atom.pos.x, atom.pos.y, atom.pos.z]
                            for atom in res
                            if not is_hydrogen_atom(atom)
                        ]
                        if len(heavy_pts) == 1 and name in METALS_AND_IONS:
                            metal_coords.extend(heavy_pts)
                        else:
                            org_heavy_coords.extend(heavy_pts)

            refined_ca_map = extract_ca_map(st)
            common_keys = sorted(set(orig_ca_map.keys()) & set(refined_ca_map.keys()))
            unaligned_rmsd, aligned_rmsd = None, None
            if len(common_keys) >= 3:
                p_arr = np.array([orig_ca_map[k] for k in common_keys])
                q_arr = np.array([refined_ca_map[k] for k in common_keys])
                unaligned_rmsd, aligned_rmsd = kabsch_rmsd(p_arr, q_arr)

            min_org_prot = None
            min_org_wat = None
            min_met_prot = None
            if org_heavy_coords and prot_heavy_coords:
                d, _ = cKDTree(np.array(prot_heavy_coords)).query(np.array(org_heavy_coords), k=1)
                min_org_prot = float(np.min(d))
            if org_heavy_coords and wat_o_coords:
                d, _ = cKDTree(np.array(wat_o_coords)).query(np.array(org_heavy_coords), k=1)
                min_org_wat = float(np.min(d))
            if metal_coords and prot_heavy_coords:
                d, _ = cKDTree(np.array(prot_heavy_coords)).query(np.array(metal_coords), k=1)
                min_met_prot = float(np.min(d))

            print("\n" + "=" * 76)
            print(
                f"🏆   [HanjariNebula OS v{VERSION} ({ENGINE_VERSION}) - "
                f"Universal Organic Quality Report]   🏆"
            )
            print("=" * 76)
            print(
                f"🧬 Total Chains          : {len(model)} (Protein: {sorted(prot_chains)}, "
                f"Water: {sorted(wat_chains)}, Hetero: {sorted(het_chains)})"
            )
            print(f"🧪 Protein Residues      : {protein_res_count}")
            if het_summary:
                h_str = ", ".join(f"{k}:{v}" for k, v in sorted(het_summary.items()))
                print(
                    f"💊 Organics / Metals     : {h_str} ({len(org_heavy_coords)} organic + "
                    f"{len(metal_coords)} metal heavy atoms)"
                )
            print(f"💧 Solvated Water (HOH)  : {water_count} (pruned {pruned_waters} clashing HOH)")
            print(f"⚛️  Total Compiled Atoms  : {total_atoms}")
            if aligned_rmsd is not None and unaligned_rmsd is not None:
                print(
                    f"📐 Backbone CA RMSD      : {aligned_rmsd:.3f} Å (aligned) / "
                    f"{unaligned_rmsd:.3f} Å (unaligned, n={len(common_keys)})"
                )
            if ligand_rmsd_report:
                for comp_id, cat, u_r, a_r in ligand_rmsd_report:
                    if u_r is not None and a_r is not None:
                        print(
                            f"🎯 Ligand Shift [{comp_id}]    : {u_r:.3f} Å (in-pocket) / "
                            f"{a_r:.3f} Å (internal RMSD) [{cat}]"
                        )
            if min_org_prot is not None:
                print(f"🧲 Min Organic-Prot Dist : {min_org_prot:.3f} Å (heavy-atom)")
            if min_org_wat is not None:
                print(f"🌊 Min Organic-HOH Dist  : {min_org_wat:.3f} Å (O-heavy)")
            if min_met_prot is not None:
                print(f"⚡ Min Metal-Prot Dist   : {min_met_prot:.3f} Å (coordination)")
            print("-" * 76)

            warnings_list = []
            if min_org_wat is not None and min_org_wat < 2.4:
                warnings_list.append(f"Close Organic-HOH O distance ({min_org_wat:.2f} Å)")
            if prot_chains & het_chains or wat_chains & het_chains:
                warnings_list.append("Chain ID overlap detected between protein/water/heterogen")

            if warnings_list:
                for w in warnings_list:
                    print(f"⚠️  [Steric Notice]: {w}")
            else:
                print(
                    "✅ [Structural Integrity]: Clean topology, zero chain collisions, "
                    "universal-organic safe."
                )
            print("=" * 76 + "\n")

        except Exception as e:
            self.log(f"❌ Exception occurred during Gemmi validation: {str(e)}")

    def run(self) -> str:
        """Executes the full CosmicDistiller universal hydration and physical co-refinement flow."""
        self._ensure_runtime_dependencies()

        self.log(
            f"🌌 CosmicDistiller Universal OS v{VERSION} starting... "
            f"Target: {os.path.basename(self.input_path)} "
            f"(Engine: {ENGINE_VERSION}, LigandMode: {self.ligand_mode})"
        )

        # 1. Universal parsing & isolation
        (
            protein_pdb,
            organic_instances,
            metal_ions,
            prot_chain_ids,
            temp_seg_to_orig_chain,
            internal_c_break_keys,
            orig_ca_map,
            orig_bfactor_map,
        ) = self.parse_and_isolate_all_components(self.input_path)

        # 2. Optional PDBFixer topology completion (MSE -> MET, missing heavy atoms without loops)
        fixed_protein_pdb = os.path.join(self.output_dir, "fixed_protein.pdb")
        used_pdbfixer = False
        if not self.skip_pdbfixer:
            try:
                from pdbfixer import PDBFixer

                fixer = PDBFixer(filename=protein_pdb)
                fixer.findMissingResidues()
                fixer.missingResidues = {}
                fixer.findNonstandardResidues()
                fixer.replaceNonstandardResidues()
                fixer.findMissingAtoms()
                fixer.addMissingAtoms()
                with open(fixed_protein_pdb, "w", encoding="utf-8") as f:
                    app.PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)
                structure_obj = app.PDBFile(fixed_protein_pdb)
                used_pdbfixer = True
            except Exception as e:
                self.log(f"⚠️ PDBFixer warning: {e}. Falling back to isolated protein PDB.")

        if not used_pdbfixer:
            # Built-in MSE -> MET safeguard when PDBFixer is skipped or absent
            prot_st_fb = gemmi.read_structure(protein_pdb)
            n_mse = _convert_mse_to_met_in_structure(prot_st_fb)
            if n_mse > 0:
                prot_st_fb.write_pdb(protein_pdb)
                self.log(
                    f"  🔧 [MSE Fallback Guard] Converted {n_mse} selenomethionine (MSE) "
                    f"residue(s) to canonical MET for AMBER ff14SB compatibility."
                )
            structure_obj = app.PDBFile(protein_pdb)

        positions_nm = structure_obj.positions.value_in_unit(unit.nanometers)
        protein_coords_ang = (
            np.array([[pos[0], pos[1], pos[2]] for pos in positions_nm], dtype=np.float64) * 10.0
            if len(positions_nm) > 0
            else np.zeros((0, 3), dtype=np.float64)
        )

        # 3. Organic- & metal-protected multi-chain hydration shell (safe for >9,999 waters)
        water_coords = self.build_hydration_shell(protein_coords_ang, organic_instances, metal_ions)

        reserved_ids = (
            set(prot_chain_ids)
            | set(temp_seg_to_orig_chain.values())
            | {inst["orig_chain"] for inst in organic_instances if inst["orig_chain"]}
        )

        water_topo = app.Topology()
        water_positions = []
        current_w_chain = None
        res_in_w_chain = 0

        # TIP3P geometry: r(O-H) = 0.09572 nm, H-O-H angle = 104.52 deg [Jorgensen et al., 1983]
        for coord in water_coords:
            if current_w_chain is None or res_in_w_chain >= MAX_WATERS_PER_CHAIN:
                w_cid = pick_unused_chain_id(
                    reserved_ids, preferred="W" if "W" not in reserved_ids else None
                )
                reserved_ids.add(w_cid)
                current_w_chain = water_topo.addChain(id=w_cid)
                res_in_w_chain = 0

            res_in_w_chain += 1
            res = water_topo.addResidue("HOH", current_w_chain, id=str(res_in_w_chain))
            o_atom = water_topo.addAtom("O", app.Element.getBySymbol("O"), res)
            h1_atom = water_topo.addAtom("H1", app.Element.getBySymbol("H"), res)
            h2_atom = water_topo.addAtom("H2", app.Element.getBySymbol("H"), res)

            o_pos = Vec3(coord[0] / 10.0, coord[1] / 10.0, coord[2] / 10.0)
            h1_pos = Vec3(o_pos.x + 0.0957, o_pos.y, o_pos.z)
            h2_pos = Vec3(o_pos.x - 0.0240, o_pos.y + 0.0926, o_pos.z)

            water_positions.extend([o_pos, h1_pos, h2_pos])
            water_topo.addBond(o_atom, h1_atom)
            water_topo.addBond(o_atom, h2_atom)

        modeller = app.Modeller(structure_obj.topology, structure_obj.positions)
        if len(water_coords) > 0:
            modeller.add(water_topo, water_positions * unit.nanometers)

        temp_hydrated_pdb = os.path.join(self.output_dir, "hydrated_temp.pdb")
        with open(temp_hydrated_pdb, "w", encoding="utf-8") as f:
            app.PDBFile.writeFile(modeller.topology, modeller.positions, f, keepIds=True)

        # 4. Universal OpenMM co-refinement
        temp_output_cif = os.path.join(self.output_dir, "distilled_temp_out.cif")
        init_params = inspect.signature(HanjariNebulaEngine_OS.__init__).parameters
        init_kwargs: Dict[str, Any] = {"max_iterations": self.max_iterations}
        for k, v in [
            ("stage1_iterations", self.stage1_iterations),
            ("tolerance", self.tolerance),
            ("restraint_k", self.restraint_k),
            ("backbone_restraint_k", self.backbone_restraint_k),
            ("pocket_restraint_k", self.pocket_restraint_k),
            ("ligand_restraint_k", self.ligand_restraint_k),
            ("metal_restraint_k", self.metal_restraint_k),
            ("planarity_k", self.planarity_k),
            ("ligand_mode", self.ligand_mode),
            ("platform_name", self.platform_name),
            ("adjust_hydrogens_for_xray", self.adjust_hydrogens_for_xray),
        ]:
            if k in init_params:
                init_kwargs[k] = v
        minimizer_engine = HanjariNebulaEngine_OS(**init_kwargs)

        min_params = inspect.signature(minimizer_engine.minimize_structure).parameters
        min_kwargs: Dict[str, Any] = {}
        all_het_xyz = [a["xyz"] for inst in organic_instances for a in inst["atoms"]] + [
            m["xyz"] for m in metal_ions
        ]
        het_arr = np.array(all_het_xyz, dtype=np.float64) if all_het_xyz else None

        if "pocket_coords_angstrom" in min_params:
            min_kwargs["pocket_coords_angstrom"] = het_arr
        if "pocket_radius_angstrom" in min_params:
            min_kwargs["pocket_radius_angstrom"] = self.pocket_radius
        if "organic_instances" in min_params:
            min_kwargs["organic_instances"] = organic_instances
        if "metal_ions" in min_params:
            min_kwargs["metal_ions"] = metal_ions
        elif "ligand_steric_atoms" in min_params and organic_instances:
            min_kwargs["ligand_steric_atoms"] = [
                (a["el"], a["xyz"][0], a["xyz"][1], a["xyz"][2])
                for inst in organic_instances
                for a in inst["atoms"]
            ]

        minimizer_engine.minimize_structure(temp_hydrated_pdb, temp_output_cif, **min_kwargs)

        # 5. Post-process, restore splits, update refined coordinates, prune clashing waters, export
        final_pdb_path = os.path.join(self.output_dir, "distilled_final.pdb")
        dry_pdb_path = (
            os.path.join(self.output_dir, "distilled_final_dry.pdb") if self.export_dry else None
        )
        final_cif_path = (
            os.path.join(self.output_dir, "distilled_final.cif") if self.export_cif else None
        )

        pruned_waters, ligand_rmsd_report = self.postprocess_and_merge_all(
            refined_cif_path=temp_output_cif,
            organic_instances=organic_instances,
            metal_ions=metal_ions,
            temp_seg_to_orig_chain=temp_seg_to_orig_chain,
            internal_c_break_keys=internal_c_break_keys,
            orig_bfactor_map=orig_bfactor_map,
            final_pdb_path=final_pdb_path,
            dry_pdb_path=dry_pdb_path,
            final_cif_path=final_cif_path,
        )

        if not self.keep_temp:
            for tmp_f in [temp_hydrated_pdb, temp_output_cif, protein_pdb, fixed_protein_pdb]:
                if os.path.exists(tmp_f):
                    os.remove(tmp_f)

        self.run_gemmi_validation(
            final_pdb_path,
            orig_ca_map,
            pruned_waters=pruned_waters,
            ligand_rmsd_report=ligand_rmsd_report,
        )
        self.log(
            f"🎉 [CosmicDistiller Universal OS v{VERSION}] Completed! Hydrated: {final_pdb_path}"
        )
        if dry_pdb_path:
            self.log(f"📄 [PRODIGY-Ready] Water-free: {dry_pdb_path}")
        return final_pdb_path


# ---------------------------------------------------------------------------
# Command-Line Interface
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments for HanjariFold2_CosmicDistiller_OS."""
    parser = argparse.ArgumentParser(
        prog="HanjariFold2_CosmicDistiller_OS_v8",
        description=(
            f"HanjariFold2_CosmicDistiller_OS v{VERSION} (Engine {ENGINE_VERSION}) — "
            "Phenix/CCP4-Free Universal Organic, Multi-Ligand, Glycan & Metal Refinement"
        ),
    )
    parser.add_argument(
        "-V", "--version",
        action="version",
        version=f"%(prog)s {VERSION} (HanjariNebulaEngine_OS {ENGINE_VERSION})",
    )
    parser.add_argument("input", help="Input structure file (.pdb, .cif, or .mmcif)")
    parser.add_argument(
        "-o", "--output-dir", default=None,
        help="Output directory (default: timestamped HF2_UNIVERSAL_OS_* folder)",
    )
    parser.add_argument(
        "--ligand-mode", default="flexible", choices=["flexible", "frozen"],
        help="Ligand refinement mode: 'flexible' (co-refine with 3D graph restraints) or 'frozen' (fixed vdW volume)",
    )
    parser.add_argument(
        "--ligand-k", type=float, default=120.0,
        help="Harmonic coordinate restraint k on flexible ligand heavy atoms in kJ/mol/nm^2 (default: 120.0)",
    )
    parser.add_argument(
        "--metal-k", type=float, default=800.0,
        help="Harmonic coordinate restraint k on metal/ion atoms in kJ/mol/nm^2 (default: 800.0)",
    )
    parser.add_argument(
        "--planarity-k", type=float, default=300000.0,
        help="Scale-invariant OOP planarity restraint k in kJ/mol/nm^2 (default: 300000.0)",
    )
    parser.add_argument(
        "--no-rename-duplicates", action="store_true",
        help="Disable auto-renaming duplicate organic_ligand names to L01, L02...",
    )
    parser.add_argument(
        "--max-iter", type=int, default=450,
        help="Stage 2 L-BFGS max iterations (default: 450)",
    )
    parser.add_argument(
        "--stage1-iter", type=int, default=150,
        help="Stage 1 H/water lock iterations (default: 150)",
    )
    parser.add_argument(
        "--tolerance", type=float, default=15.0,
        help="L-BFGS convergence tolerance in kJ/mol/nm (default: 15.0)",
    )
    parser.add_argument(
        "--restraint-k", type=float, default=60.0,
        help="Sidechain heavy-atom restraint k in kJ/mol/nm^2 (default: 60.0)",
    )
    parser.add_argument(
        "--backbone-k", type=float, default=300.0,
        help="Backbone heavy-atom restraint k in kJ/mol/nm^2 (default: 300.0)",
    )
    parser.add_argument(
        "--pocket-k", type=float, default=180.0,
        help="Pocket sidechain restraint k in kJ/mol/nm^2 (default: 180.0)",
    )
    parser.add_argument(
        "--pocket-radius", type=float, default=4.5,
        help="Pocket shielding radius around organics/metals in Å (default: 4.5)",
    )
    parser.add_argument(
        "--water-spacing", type=float, default=4.5,
        help="Hydration grid spacing in Å (default: 4.5)",
    )
    parser.add_argument(
        "--pre-water-clearance", type=float, default=3.2,
        help="Pre-minimization water-organic exclusion radius in Å (default: 3.2)",
    )
    parser.add_argument(
        "--pre-metal-clearance", type=float, default=2.4,
        help="Pre-minimization water-metal exclusion radius in Å (default: 2.4)",
    )
    parser.add_argument(
        "--water-o-cutoff", type=float, default=2.6,
        help="Post-minimization water O-organic clash cutoff in Å (default: 2.6)",
    )
    parser.add_argument(
        "--water-h-cutoff", type=float, default=2.0,
        help="Post-minimization water H-organic clash cutoff in Å (default: 2.0)",
    )
    parser.add_argument(
        "--metal-water-o-cutoff", type=float, default=1.9,
        help="Post-minimization water O-metal clash cutoff in Å (default: 1.9)",
    )
    parser.add_argument(
        "--metal-water-h-cutoff", type=float, default=1.5,
        help="Post-minimization water H-metal clash cutoff in Å (default: 1.5)",
    )
    parser.add_argument(
        "--ligand-chain", default="auto",
        help="Target chain ID for first organic ligand (default: auto)",
    )
    parser.add_argument(
        "--platform", default="auto", choices=["auto", "CPU", "CUDA", "OpenCL"],
        help="OpenMM compute platform (default: auto)",
    )
    parser.add_argument(
        "--no-dry", action="store_true",
        help="Disable generating distilled_final_dry.pdb",
    )
    parser.add_argument(
        "--export-cif", action="store_true",
        help="Also export distilled_final.cif",
    )
    parser.add_argument(
        "--keep-temp", action="store_true",
        help="Keep intermediate temp files",
    )
    parser.add_argument(
        "--skip-pdbfixer", action="store_true",
        help="Skip PDBFixer preprocessing step",
    )
    parser.add_argument(
        "--no-xray-h-adjust", action="store_true",
        help="Keep AMBER nuclear X-H bond lengths instead of X-ray electron-cloud rescaling",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning POSIX exit status."""
    args = parse_args(argv)
    try:
        runner = HanjariFold2CosmicDistiller_OS_v8(
            input_path=args.input,
            output_dir=args.output_dir,
            max_iterations=args.max_iter,
            stage1_iterations=args.stage1_iter,
            tolerance=args.tolerance,
            restraint_k=args.restraint_k,
            backbone_restraint_k=args.backbone_k,
            pocket_restraint_k=args.pocket_k,
            ligand_restraint_k=args.ligand_k,
            metal_restraint_k=args.metal_k,
            planarity_k=args.planarity_k,
            ligand_mode=args.ligand_mode,
            rename_duplicates=not args.no_rename_duplicates,
            pocket_radius=args.pocket_radius,
            water_spacing=args.water_spacing,
            pre_water_organic_clearance=args.pre_water_clearance,
            pre_water_metal_clearance=args.pre_metal_clearance,
            post_water_o_cutoff=args.water_o_cutoff,
            post_water_h_cutoff=args.water_h_cutoff,
            metal_water_o_cutoff=args.metal_water_o_cutoff,
            metal_water_h_cutoff=args.metal_water_h_cutoff,
            ligand_chain=args.ligand_chain,
            platform_name=args.platform,
            export_dry=not args.no_dry,
            export_cif=args.export_cif,
            keep_temp=args.keep_temp,
            skip_pdbfixer=args.skip_pdbfixer,
            adjust_hydrogens_for_xray=not args.no_xray_h_adjust,
        )
        runner.run()
        return 0
    except (ImportError, FileNotFoundError, ValueError) as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
