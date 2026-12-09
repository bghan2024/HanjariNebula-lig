# -*- coding: utf-8 -*-
"""
HanjariNebulaEngine_OS v3.2.1 (Universal Organic, Multi-Ligand, Glycan & Metal OpenMM Edition)
==============================================================================================

A 100% Phenix-free, CCP4-free, map-free hybrid physical refinement engine built on OpenMM 8
and AMBER ff14SB / TIP3P. Designed for all-atom steric relaxation and geometry refinement of
proteins in complex with arbitrary small-molecule ligands, multi-ligand assemblies, covalent
inhibitors, branched N/O-glycans, organometallic cofactors (heme, chlorophyll, Fe-S clusters),
strained 3D aliphatic cages (e.g., cubane, adamantane), post-translational modifications (PTMs),
monatomic metals/ions, and explicit hydration shells.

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

Physical & Mathematical Formulation
-----------------------------------
The hybrid potential energy function minimized via two-stage L-BFGS optimization is:

.. math::

    E_{\\text{total}} = E_{\\text{ff14SB/TIP3P}}
                      + E_{\\text{pos}}
                      + E_{\\text{org,bond}}
                      + E_{\\text{org,angle}}
                      + E_{\\text{org,planar}}
                      + E_{\\text{org/met,NB}}

where:
  - :math:`E_{\\text{ff14SB/TIP3P}}` is the AMBER ff14SB protein force field [Maier et al., 2015]
    coupled with explicit TIP3P water [Jorgensen et al., 1983] under non-periodic 1.2 nm cutoff.
  - :math:`E_{\\text{pos}} = \\sum_i k_{\\text{scale}} \\, k_{0,i} \\, \\|\\mathbf{r}_i - \\mathbf{r}_{0,i}\\|^2`
    is a hierarchical quadratic positional restraint anchoring backbone atoms
    (``backbone_restraint_k``), binding-pocket side chains (``pocket_restraint_k``), bulk side
    chains (``restraint_k``), flexible ligands (``ligand_restraint_k``), and metals
    (``metal_restraint_k``). Stage 1 applies ``k_scale = stage1_k_scale`` (default 40x) to relax
    hydrogens and solvent first; Stage 2 sets ``k_scale = 1.0`` for full heavy-atom co-refinement.
  - :math:`E_{\\text{org,bond}} = \\sum_{(i,j)} \\frac{1}{2} k_b (r_{ij} - r_{0,ij})^2` and
    :math:`E_{\\text{org,angle}} = \\sum_{(u,c,w)} \\frac{1}{2} k_\\theta (\\theta_{ucw} - \\theta_{0,ucw})^2`
    preserve ligand/glycan/cofactor covalent connectivity and local valence geometry inferred from
    Cordero covalent radii [Cordero et al., 2008] with crystallographic-grade stiffness
    (:math:`k_b = 2.5\\times 10^5\\,\\text{kJ mol}^{-1}\\text{nm}^{-2}`,
    :math:`k_\\theta = 1500\\,\\text{kJ mol}^{-1}\\text{rad}^{-2}`) [Engh & Huber, 1991].
  - :math:`E_{\\text{org,planar}} = \\sum_{(1,2,3,4)} \\frac{1}{2} k_{\\text{oop}} \\, d_{\\text{oop}}^2`
    is a scale-invariant normalized point-to-plane restraint applied exclusively to flat 5/6-membered
    aromatic/conjugated rings (SVD max out-of-plane deviation < 0.18 A) and acyclic :math:`sp^2`
    trigonal centers (angle sum > 351 deg), leaving 3D aliphatic cages strictly unflattened.
  - :math:`E_{\\text{org/met,NB}}` couples Lennard-Jones 12-6 parameters (GAFF/UFF/Li-Merz inspired)
    and charge-neutral bond-increment partial charges with full 1-2/1-3 exclusions and 0.5-scaled
    1-4 interactions across both intra-cluster and protein-organic covalent links.
  - Post-minimization X-H bond vectors are optionally rescaled to X-ray electron-cloud centroids
    for direct compatibility with Phenix / MolProbity validation [Word et al., 1999; Allen & Bruno,
    2010; Williams et al., 2018].

References
----------
1. Eastman, P. et al. (2024). OpenMM 8: Molecular Dynamics Simulation with Machine Learning
   Potentials. *J. Phys. Chem. B*, 128(1), 109-116. https://doi.org/10.1021/acs.jpcb.3c06662
2. Maier, J. A. et al. (2015). ff14SB: Improving the Accuracy of Protein Side Chain and Backbone
   Parameters from ff99SB. *J. Chem. Theory Comput.*, 11(8), 3696-3713.
   https://doi.org/10.1021/acs.jctc.5b00255
3. Jorgensen, W. L. et al. (1983). Comparison of simple potential functions for simulating liquid
   water. *J. Chem. Phys.*, 79(2), 926-935. https://doi.org/10.1063/1.445869
4. Cordero, B. et al. (2008). Covalent radii revisited. *Dalton Trans.*, (21), 2832-2838.
   https://doi.org/10.1039/b801115j
5. Wang, J. et al. (2004). Development and testing of a general Amber force field (GAFF).
   *J. Comput. Chem.*, 25(9), 1157-1174. https://doi.org/10.1002/jcc.20035
6. Rappe, A. K. et al. (1992). UFF, a full periodic table force field for molecular mechanics
   and molecular dynamics simulations. *J. Am. Chem. Soc.*, 114(25), 10024-10035.
   https://doi.org/10.1021/ja00051a040
7. Li, P., Roberts, B. P., Chakravorty, D. K., & Merz, K. M., Jr. (2013). Rational Design of
   Particle Mesh Ewald Compatible Lennard-Jones Parameters for +2 Metal Cations in Explicit
   Solvent. *J. Chem. Theory Comput.*, 9(6), 2733-2748. https://doi.org/10.1021/ct400146w
8. Li, P., Song, L. F., & Merz, K. M., Jr. (2015). Systematic Parameterization of Monovalent Ions
   Employing the Nonbonded Model. *J. Chem. Theory Comput.*, 11(4), 1645-1657.
   https://doi.org/10.1021/ct500918t
9. Gasteiger, J., & Marsili, M. (1980). Iterative partial equalization of orbital
   electronegativity—a rapid access to atomic charges. *Tetrahedron*, 36(22), 3219-3228.
   https://doi.org/10.1016/0040-4020(80)80168-2
10. Engh, R. A., & Huber, R. (1991). Accurate bond and angle parameters for X-ray protein
    structure refinement. *Acta Crystallogr. A*, 47(4), 392-400.
    https://doi.org/10.1107/S0108767391001071
11. Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale
    optimization. *Math. Program.*, 45(1-3), 503-528. https://doi.org/10.1007/BF01589116
12. Word, J. M. et al. (1999). Visualizing and quantifying molecular goodness-of-fit:
    Small-probe contact dots with explicit hydrogen atoms. *J. Mol. Biol.*, 285(4), 1711-1733.
    https://doi.org/10.1006/jmbi.1998.2400
13. Allen, F. H., & Bruno, I. J. (2010). Bond lengths in organic and metal-organic compounds
    revisited: X-H bond lengths from neutron diffraction data. *Acta Crystallogr. B*, 66(3),
    380-386. https://doi.org/10.1107/S0108768110012048
14. Williams, C. J. et al. (2018). MolProbity: More and better reference data for improved
    all-atom structure validation. *Protein Sci.*, 27(1), 293-315.
    https://doi.org/10.1002/pro.3330

Changelog Highlights
--------------------
v3.2.1 (Release Hardening):
  - Guarded deg-2 planar improper construction against duplicate atom indices in fused 3-membered
    ring motifs (preventing OpenMM CustomCompoundBondForce duplicate-particle errors).
  - Deduplicated detected planar cycles via frozenset and added `replace=True` on NonbondedForce
    exceptions for defensive topology stability.
  - Completed periodic-table coverage for alkali/alkaline-earth/heavy metals (`LI`, `RB`, `SR`,
    `CS`, `BA`, `PB`) and fallback `H` LJ/radii/valence/electronegativity entries.
  - Deferred OpenMM import errors until engine instantiation so geometry/topology utilities can
    be unit-tested and documented cleanly in lightweight environments.
  - Enforced explicit UTF-8 file I/O, stricter mmCIF `_atom_site` line matching, input parameter
    validation, and optional `adjust_hydrogens_for_xray` toggle.
v3.2.0:
  - Inter-instance covalent clustering for multi-residue glycan trees and polymeric heterogens.
  - Protein-organic covalent link perception with harmonic bonds and 1-2/1-3 exclusions.
  - Organometallic cofactor perception (heme/chlorophyll/Fe-S) and zinc-finger/covalent CYM guard.
  - Altloc restraint guard, element-aware bond bounds, and format-safe PDB/mmCIF export.
"""

from collections import defaultdict
import os
import string
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None

_OPENMM_IMPORT_ERROR: Optional[ImportError] = None
try:
    from openmm.app import (
        CutoffNonPeriodic,
        ForceField,
        Modeller,
        PDBFile,
        PDBxFile,
        Simulation,
        Topology,
    )
    from openmm import LocalEnergyMinimizer, Platform, Vec3, VerletIntegrator
    import openmm as mm
    import openmm.unit as unit

    _OPENMM_AVAILABLE = True
except ImportError as _exc:
    _OPENMM_AVAILABLE = False
    _OPENMM_IMPORT_ERROR = _exc
    CutoffNonPeriodic = None  # type: ignore[assignment]
    ForceField = None  # type: ignore[assignment]
    Modeller = None  # type: ignore[assignment]
    PDBFile = None  # type: ignore[assignment]
    PDBxFile = None  # type: ignore[assignment]
    Simulation = None  # type: ignore[assignment]
    Topology = None  # type: ignore[assignment]
    LocalEnergyMinimizer = None  # type: ignore[assignment]
    Platform = None  # type: ignore[assignment]
    Vec3 = None  # type: ignore[assignment]
    VerletIntegrator = None  # type: ignore[assignment]
    mm = None  # type: ignore[assignment]
    unit = None  # type: ignore[assignment]


__version__ = "3.2.1"
__author__ = "Han Byeong-gu"
__email__ = "hanbyeonggu@gmail.com"
__license__ = "HanjariNebula Academic Free / Commercial Contract License"

__all__ = [
    "BACKBONE_HEAVY_ATOMS",
    "AROMATIC_RESIDUES",
    "AROMATIC_RING_CARBONS",
    "METAL_ELEMENTS",
    "CYM_COORD_METALS",
    "COV_RADII_ANG",
    "MAX_VALENCE",
    "ATOMIC_MASS_DA",
    "PAULING_EN",
    "ELEMENT_LJ_PARAMS",
    "METAL_FORMAL_CHARGES",
    "build_covalent_graph_and_topology",
    "_cluster_covalent_organic_instances",
    "HanjariNebulaEngine_OS",
]


# ---------------------------------------------------------------------------
# Physical Constants & Element Parameter Tables
# ---------------------------------------------------------------------------

# Polypeptide main-chain heavy atoms receiving elevated backbone positional restraints
BACKBONE_HEAVY_ATOMS: Set[str] = {"N", "CA", "C", "O", "OXT"}

# Canonical & Amber protonation-state aromatic residues for sp2 C-H bond length rescaling
AROMATIC_RESIDUES: Set[str] = {"PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP"}
AROMATIC_RING_CARBONS: Set[str] = {
    "CG", "CD1", "CD2", "CE1", "CE2", "CE3", "CZ", "CZ2", "CZ3", "CH2"
}

# Alkali, alkaline-earth, post-transition, and transition metals recognized in complexes
METAL_ELEMENTS: Set[str] = {
    "LI", "NA", "MG", "AL", "K", "CA", "MN", "FE", "CO", "NI", "CU", "ZN",
    "RB", "SR", "RU", "PD", "AG", "CD", "CS", "BA", "PT", "AU", "HG", "PB",
}

# Thiophilic metals that commonly coordinate deprotonated cysteine thiolate (CYM)
CYM_COORD_METALS: Set[str] = {"ZN", "FE", "CU", "CD", "HG", "CO", "NI"}

# Single-bond covalent radii in Angstroms from CSD statistical analysis:
# Cordero et al., Dalton Trans. (2008), 2832-2838. DOI: 10.1039/b801115j
# Note: Low-spin transition-metal radii are used for Fe/Co/Mn to reflect heme/Fe-S/organometallic cores.
COV_RADII_ANG: Dict[str, float] = {
    "H": 0.31, "D": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "SI": 1.11, "P": 1.07, "S": 1.05, "CL": 1.02, "SE": 1.20, "BR": 1.20, "I": 1.39,
    # Alkali, alkaline-earth, post-transition, and transition metals
    "LI": 1.28, "NA": 1.66, "MG": 1.41, "AL": 1.21, "K": 2.03, "CA": 1.76,
    "MN": 1.39, "FE": 1.32, "CO": 1.26, "NI": 1.24, "CU": 1.32, "ZN": 1.22,
    "RB": 2.20, "SR": 1.95, "RU": 1.46, "PD": 1.39, "AG": 1.45, "CD": 1.44,
    "CS": 2.44, "BA": 2.15, "PT": 1.36, "AU": 1.36, "HG": 1.32, "PB": 1.46,
}

# Maximum allowed coordination / covalent degree per element during greedy graph perception
MAX_VALENCE: Dict[str, int] = {
    "H": 1, "D": 1, "F": 1, "CL": 1, "BR": 1, "I": 1,
    "O": 2, "S": 6, "SE": 6, "N": 4, "P": 5, "C": 4, "B": 4, "SI": 4,
    "LI": 4, "NA": 6, "MG": 6, "AL": 6, "K": 8, "CA": 8,
    "MN": 6, "FE": 6, "CO": 6, "NI": 6, "CU": 6, "ZN": 6,
    "RB": 8, "SR": 8, "RU": 6, "PD": 6, "AG": 4, "CD": 6,
    "CS": 8, "BA": 8, "PT": 6, "AU": 4, "HG": 4, "PB": 6,
}

# Standard IUPAC atomic weights in Daltons (g/mol)
ATOMIC_MASS_DA: Dict[str, float] = {
    "H": 1.008, "D": 2.014, "LI": 6.94, "B": 10.81, "C": 12.011, "N": 14.007,
    "O": 15.999, "F": 18.998, "NA": 22.990, "MG": 24.305, "AL": 26.982,
    "SI": 28.085, "P": 30.974, "S": 32.06, "CL": 35.45, "K": 39.098,
    "CA": 40.078, "MN": 54.938, "FE": 55.845, "CO": 58.933, "NI": 58.693,
    "CU": 63.546, "ZN": 65.38, "SE": 78.971, "BR": 79.904, "RB": 85.468,
    "SR": 87.62, "RU": 101.07, "PD": 106.42, "AG": 107.87, "CD": 112.41,
    "I": 126.904, "CS": 132.91, "BA": 137.33, "PT": 195.08, "AU": 196.97,
    "HG": 200.59, "PB": 207.2,
}

# Pauling-Allred electronegativity scale used for charge-neutral bond-increment equilibration
# (inspired by Gasteiger & Marsili, Tetrahedron 1980, 36, 3219-3228)
PAULING_EN: Dict[str, float] = {
    "H": 2.20, "D": 2.20, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44, "F": 3.98,
    "SI": 1.90, "P": 2.19, "S": 2.58, "CL": 3.16, "SE": 2.55, "BR": 2.96, "I": 2.66,
    "LI": 0.98, "NA": 0.93, "MG": 1.31, "AL": 1.61, "K": 0.82, "CA": 1.00,
    "MN": 1.55, "FE": 1.83, "CO": 1.88, "NI": 1.91, "CU": 1.90, "ZN": 1.65,
    "RB": 0.82, "SR": 0.95, "RU": 2.20, "PD": 2.20, "AG": 1.93, "CD": 1.69,
    "CS": 0.79, "BA": 0.89, "PT": 2.28, "AU": 2.54, "HG": 2.00, "PB": 2.33,
}

# Lennard-Jones 12-6 nonbonded parameters: (sigma [nm], epsilon [kJ/mol])
# Organic elements: GAFF / AMBER consensus [Wang et al., 2004] & UFF [Rappe et al., 1992].
# Metal cations & halide ions: TIP3P-compatible 12-6 ion parameterizations
# [Li, Roberts, Chakravorty & Merz, 2013; Li, Song & Merz, 2015].
ELEMENT_LJ_PARAMS: Dict[str, Tuple[float, float]] = {
    "H":  (0.2650, 0.066),
    "D":  (0.2650, 0.066),
    "C":  (0.3400, 0.360),
    "N":  (0.3250, 0.711),
    "O":  (0.2960, 0.879),
    "S":  (0.3560, 1.046),
    "P":  (0.3740, 0.837),
    "F":  (0.3118, 0.255),
    "CL": (0.3471, 1.109),
    "BR": (0.3955, 1.339),
    "I":  (0.4187, 1.674),
    "B":  (0.3638, 0.397),
    "SI": (0.3826, 1.682),
    "SE": (0.3746, 1.218),
    "ZN": (0.2462, 0.052),
    "MG": (0.2691, 0.464),
    "FE": (0.2594, 0.054),
    "CA": (0.3028, 0.996),
    "MN": (0.2638, 0.054),
    "CU": (0.3114, 0.021),
    "CO": (0.2559, 0.059),
    "NI": (0.2525, 0.063),
    "NA": (0.2439, 0.366),
    "K":  (0.3038, 0.810),
    "LI": (0.2126, 0.076),
    "RB": (0.3314, 0.711),
    "CS": (0.3520, 0.376),
    "SR": (0.3103, 0.494),
    "BA": (0.3370, 0.197),
    "CD": (0.2620, 0.054),
    "HG": (0.2660, 0.054),
    "AL": (0.2580, 0.090),
    "RU": (0.2640, 0.059),
    "PD": (0.2580, 0.059),
    "AG": (0.2800, 0.059),
    "PT": (0.2620, 0.059),
    "AU": (0.2630, 0.059),
    "PB": (0.3100, 0.080),
}

# Default physiological formal charges (in elementary charge units, e) for monatomic ions
METAL_FORMAL_CHARGES: Dict[str, float] = {
    "ZN": 2.0, "MG": 2.0, "CA": 2.0, "FE": 2.0, "FE2": 2.0, "FE3": 3.0,
    "MN": 2.0, "CU": 2.0, "CO": 2.0, "NI": 2.0, "CD": 2.0, "HG": 2.0,
    "SR": 2.0, "BA": 2.0, "PB": 2.0, "PT": 2.0, "PD": 2.0, "RU": 2.0,
    "NA": 1.0, "K": 1.0, "LI": 1.0, "RB": 1.0, "CS": 1.0, "AG": 1.0, "AU": 1.0,
    "CL": -1.0, "BR": -1.0, "IOD": -1.0, "I": -1.0, "F": -1.0,
    "AL": 3.0,
}


# ---------------------------------------------------------------------------
# Universal Covalent Graph & Topology Perception
# ---------------------------------------------------------------------------

def build_covalent_graph_and_topology(atoms: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Perceives a self-consistent 3D molecular mechanics topology from raw heavy-atom coordinates.

    This force-field-agnostic topology builder infers:
      1. Covalent and organometallic coordination bonds via Cordero covalent radii
         (with distance-sorted greedy valence enforcement).
      2. Three-body harmonic valence angles around every atom of degree >= 2.
      3. Acyclic :math:`sp^2` trigonal planar centers (angle sum > 351.0 deg, normalized to 360 deg).
      4. Flat 5- and 6-membered aromatic/conjugated rings via SVD best-fit plane analysis
         (maximum out-of-plane deviation < 0.18 A), without flattening 3D aliphatic rings or
         strained cages (e.g., cyclohexane, cubane, adamantane).
      5. Scale-invariant improper-planarity quadruples `(c, n1, n2, n3)` for both degree-3 and
         degree-2 planar ring centers.
      6. Exact shortest-path topological separation (BFS up to 3 hops) for 1-2/1-3 nonbonded
         exclusions and 1-4 nonbonded scaling.
      7. Strictly net-neutral partial charges via first-order Pauling electronegativity bond
         charge increments (:math:`\\Delta q_{ij} = \\text{clip}(\\kappa (\\chi_j - \\chi_i), -0.35, 0.35)`).

    Parameters
    ----------
    atoms : sequence of dict
        List of atom dictionaries, each containing at least:
          - ``"el"`` (str): Chemical element symbol (e.g., ``"C"``, ``"N"``, ``"FE"``).
          - ``"xyz"`` (array-like of 3 floats): Cartesian coordinates in Angstroms.

    Returns
    -------
    dict
        Topology dictionary containing:
          - ``"adj"`` : ``defaultdict(list)`` mapping atom index -> bonded neighbor indices.
          - ``"bonds"`` : ``list[tuple[int, int, float]]`` of ``(i, j, ideal_dist_nm)``.
          - ``"angles"`` : ``list[tuple[int, int, int, float]]`` of ``(u, c, w, angle_rad)``.
          - ``"planar_impropers"`` : ``list[tuple[int, int, int, int]]`` of 4-atom plane quads.
          - ``"sp2_trigonal_centers"`` : ``set[int]`` of detected trigonal planar atom indices.
          - ``"pairs_12_13"`` : ``set[tuple[int, int]]`` of sorted 1-2 and 1-3 atom pairs.
          - ``"pairs_14"`` : ``set[tuple[int, int]]`` of sorted 1-4 atom pairs.
          - ``"charges"`` : ``list[float]`` of net-neutral partial charges in elementary charge units.

    References
    ----------
    - Cordero et al. (2008), *Dalton Trans.*, 2832-2838. DOI: 10.1039/b801115j
    - Gasteiger & Marsili (1980), *Tetrahedron*, 36(22), 3219-3228.
      DOI: 10.1016/0040-4020(80)80168-2
    """
    n = len(atoms)
    adj: Dict[int, List[int]] = defaultdict(list)
    candidate_edges: List[Tuple[float, int, int]] = []

    coords = (
        np.array([np.asarray(a["xyz"], dtype=np.float64) for a in atoms], dtype=np.float64)
        if n > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    els = [str(a["el"]).strip().upper() for a in atoms]

    # Spatial acceleration for large heterogen clusters (e.g., N-glycan trees, nucleic oligos)
    if cKDTree is not None and n > 64:
        tree = cKDTree(coords)
        raw_pairs = sorted(tree.query_pairs(r=3.20))
    else:
        raw_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    for i, j in raw_pairs:
        el_i, el_j = els[i], els[j]
        ri = COV_RADII_ANG.get(el_i, 0.80)
        rj = COV_RADII_ANG.get(el_j, 0.80)
        dist = float(np.linalg.norm(coords[i] - coords[j]))
        # Slightly wider tolerance for transition-metal coordination (e.g., Heme Fe-N ~2.05 A)
        tol = 0.55 if (el_i in METAL_ELEMENTS or el_j in METAL_ELEMENTS) else 0.45
        if 0.75 <= dist <= (ri + rj + tol):
            candidate_edges.append((dist, i, j))

    # Shortest-first greedy acceptance respects atomic valence limits cleanly
    candidate_edges.sort(key=lambda x: x[0])
    bonds: List[Tuple[int, int, float]] = []
    for dist, i, j in candidate_edges:
        el_i, el_j = els[i], els[j]
        if len(adj[i]) >= MAX_VALENCE.get(el_i, 6):
            continue
        if len(adj[j]) >= MAX_VALENCE.get(el_j, 6):
            continue
        adj[i].append(j)
        adj[j].append(i)
        ri = COV_RADII_ANG.get(el_i, 0.80)
        rj = COV_RADII_ANG.get(el_j, 0.80)
        # Element-aware target bond bounds prevent distorted input bonds from locking in clashes
        min_b = max(1.05, 0.74 * (ri + rj))
        max_b = min(2.60, 1.30 * (ri + rj))
        ideal_dist_nm = float(np.clip(dist, min_b, max_b)) / 10.0
        bonds.append((i, j, ideal_dist_nm))

    # 3-body valence angles + acyclic sp2 trigonal center perception (angle sum > 351 deg)
    angles: List[Tuple[int, int, int, float]] = []
    sp2_trigonal_centers: Set[int] = set()
    for c in range(n):
        nbs = adj[c]
        if len(nbs) < 2:
            continue
        el_c = els[c]
        p_c = coords[c]
        local_angles: List[Tuple[int, int, int, float]] = []
        for idx1 in range(len(nbs)):
            for idx2 in range(idx1 + 1, len(nbs)):
                u, w = nbs[idx1], nbs[idx2]
                v1 = coords[u] - p_c
                v2 = coords[w] - p_c
                norm_prod = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                if norm_prod < 1e-8:
                    continue
                cos_ang = float(np.clip(np.dot(v1, v2) / norm_prod, -1.0, 1.0))
                ang_rad = float(np.arccos(cos_ang))
                local_angles.append((u, c, w, ang_rad))

        # Normalize near-planar trigonal centers (amides, esters, carboxylates, guanidiniums,
        # sp2 alkenes, aromatic ring junctions) so sum of equilibrium angles equals exactly 2*pi
        if el_c not in METAL_ELEMENTS and len(nbs) == 3 and len(local_angles) == 3:
            ang_sum_rad = sum(x[3] for x in local_angles)
            ang_sum_deg = float(np.degrees(ang_sum_rad))
            if ang_sum_deg > 351.0 and ang_sum_rad > 1e-8:
                sp2_trigonal_centers.add(c)
                scale = (2.0 * np.pi) / ang_sum_rad
                local_angles = [(u, c, w, rad * scale) for (u, c, w, rad) in local_angles]

        angles.extend(local_angles)

    # Detect flat 5- or 6-membered organic rings via SVD best-fit plane analysis.
    # Constraining degree <= 3 and max out-of-plane deviation < 0.18 A selectively targets
    # aromatic/conjugated rings while leaving saturated rings & 3D cages (cubane/adamantane) untouched.
    planar_ring_atoms: Set[int] = set()
    planar_cycles_seen: Set[frozenset] = set()
    planar_cycles: List[Set[int]] = []
    for start in range(n):
        if els[start] in METAL_ELEMENTS or len(adj[start]) < 2 or len(adj[start]) > 3:
            continue
        stack: List[Tuple[int, List[int]]] = [(start, [start])]
        while stack:
            curr, path = stack.pop()
            if len(path) > 6:
                continue
            for nxt in adj[curr]:
                if nxt == start and len(path) in (5, 6):
                    cyc_frozen = frozenset(path)
                    if cyc_frozen in planar_cycles_seen:
                        continue
                    if all(els[idx] not in METAL_ELEMENTS and len(adj[idx]) <= 3 for idx in path):
                        pts = coords[path]
                        pts_c = pts - pts.mean(axis=0)
                        _, _, vh = np.linalg.svd(pts_c)
                        normal = vh[-1]
                        max_oop = float(np.max(np.abs(pts_c @ normal)))
                        if max_oop < 0.18:
                            planar_cycles_seen.add(cyc_frozen)
                            planar_ring_atoms.update(path)
                            planar_cycles.append(set(path))
                elif (
                    nxt not in path
                    and nxt > start
                    and len(path) < 6
                    and els[nxt] not in METAL_ELEMENTS
                ):
                    stack.append((nxt, path + [nxt]))

    # Assemble 4-atom planarity quadruples for all planar ring atoms and acyclic sp2 centers
    all_planar_centers = planar_ring_atoms | sp2_trigonal_centers
    planar_impropers: List[Tuple[int, int, int, int]] = []
    seen_quads: Set[Tuple[Any, ...]] = set()

    for c in sorted(all_planar_centers):
        if els[c] in METAL_ELEMENTS:
            continue
        nbs = adj[c]
        if len(nbs) == 3:
            quad = (c, nbs[0], nbs[1], nbs[2])
            key = ("deg3", c, tuple(sorted(nbs)))
            if key not in seen_quads:
                seen_quads.add(key)
                planar_impropers.append(quad)
        elif len(nbs) == 2 and c in planar_ring_atoms:
            n1, n2 = nbs[0], nbs[1]
            # Prefer a 4th atom belonging to the same planar cycle and strictly distinct from (c, n1, n2)
            same_cyc_ext: List[int] = []
            for cyc_set in planar_cycles:
                if c in cyc_set and n1 in cyc_set:
                    same_cyc_ext.extend(
                        x for x in adj[n1] if x != c and x != n2 and x in cyc_set
                    )
            ring_ext = same_cyc_ext or [
                x for x in adj[n1] if x != c and x != n2 and x in planar_ring_atoms
            ]
            if ring_ext:
                ext_atom = ring_ext[0]
                quad = (c, n1, n2, ext_atom)
                key = ("deg2", c, n1, n2, ext_atom)
                if key not in seen_quads:
                    seen_quads.add(key)
                    planar_impropers.append(quad)

    # Exact shortest-path topological distances (BFS up to 3 hops) for 1-2/1-3 exclusions & 1-4 pairs
    pairs_12_13: Set[Tuple[int, int]] = set()
    pairs_14: Set[Tuple[int, int]] = set()
    for src in range(n):
        visited = {src: 0}
        queue = [src]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            d = visited[u]
            if d >= 3:
                continue
            for v in adj[u]:
                if v not in visited:
                    visited[v] = d + 1
                    queue.append(v)
                    if src < v:
                        if d + 1 in (1, 2):
                            pairs_12_13.add((src, v))
                        elif d + 1 == 3:
                            pairs_14.add((src, v))

    # Electronegativity-equilibrated net-neutral bond-increment partial charges
    # Guarantees sum(charges) == 0.0 per connected component for electrostatically stable refinement
    charges = [0.0] * n
    kappa = 0.22
    for i, j, _ in bonds:
        en_i = PAULING_EN.get(els[i], 2.55)
        en_j = PAULING_EN.get(els[j], 2.55)
        dq = float(np.clip(kappa * (en_j - en_i), -0.35, 0.35))
        charges[i] += dq
        charges[j] -= dq

    return {
        "adj": adj,
        "bonds": bonds,
        "angles": angles,
        "planar_impropers": planar_impropers,
        "sp2_trigonal_centers": sp2_trigonal_centers,
        "pairs_12_13": pairs_12_13,
        "pairs_14": pairs_14,
        "charges": charges,
    }


def _cluster_covalent_organic_instances(
    organic_instances: Sequence[Dict[str, Any]],
) -> List[List[int]]:
    """
    Partitions heterogen instances into covalently connected components via Union-Find.

    Adjacent heterogen residues joined by covalent linkages—such as N/O-linked glycan trees
    (``NAG-NAG-BMA-MAN``), dinucleotides, or multi-residue peptidomimetic ligands—are grouped
    into a single cluster before invoking :func:`build_covalent_graph_and_topology`. This ensures
    inter-residue covalent bonds, valence angles, and 1-2/1-3 nonbonded exclusions are constructed
    seamlessly without steric explosions across glycosidic or phosphodiester linkages.

    Parameters
    ----------
    organic_instances : sequence of dict
        List of organic/glycan/PTM/nucleic residue records, each containing an ``"atoms"`` list.

    Returns
    -------
    list of list of int
        Groups of instance indices representing covalently unified clusters.
    """
    m = len(organic_instances)
    if m <= 1:
        return [[i] for i in range(m)] if m == 1 else []

    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    all_coords: List[np.ndarray] = []
    all_owner: List[int] = []
    all_els: List[str] = []
    for inst_idx, inst in enumerate(organic_instances):
        for atom_rec in inst.get("atoms", []):
            all_coords.append(np.asarray(atom_rec["xyz"], dtype=np.float64))
            all_owner.append(inst_idx)
            all_els.append(str(atom_rec["el"]).strip().upper())

    if len(all_coords) >= 2:
        coords_arr = np.array(all_coords, dtype=np.float64)
        if cKDTree is not None:
            tree = cKDTree(coords_arr)
            pairs = tree.query_pairs(r=2.50)
        else:
            pairs = [
                (i, j)
                for i in range(len(coords_arr))
                for j in range(i + 1, len(coords_arr))
                if np.linalg.norm(coords_arr[i] - coords_arr[j]) <= 2.50
            ]
        for i, j in pairs:
            if all_owner[i] == all_owner[j]:
                continue
            ri = COV_RADII_ANG.get(all_els[i], 0.80)
            rj = COV_RADII_ANG.get(all_els[j], 0.80)
            dist = float(np.linalg.norm(coords_arr[i] - coords_arr[j]))
            if 0.75 <= dist <= (ri + rj + 0.40):
                union(all_owner[i], all_owner[j])

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(m):
        groups[find(i)].append(i)
    return list(groups.values())


# ---------------------------------------------------------------------------
# Main Refinement Engine Class
# ---------------------------------------------------------------------------

class HanjariNebulaEngine_OS:
    """
    Universal OpenMM physical co-refinement engine for protein-ligand-glycan-metal complexes.

    Backward-compatible with v1.x / v2.x / v3.0 / v3.1 call signatures while supporting
    multi-residue glycan clustering, protein-organic covalent links, organometallic cofactors,
    deprotonated CYM protection at metal/covalent sites, and two-stage L-BFGS minimization.

    Parameters
    ----------
    max_iterations : int, default=450
        Maximum Stage 2 L-BFGS iterations (0 runs until convergence tolerance).
    stage1_iterations : int, default=150
        Maximum Stage 1 L-BFGS iterations for hydrogen/hydration pre-relaxation under heavy-atom
        locking (``k_scale = stage1_k_scale``).
    tolerance : float, default=15.0
        L-BFGS RMS force convergence tolerance in ``kJ/(mol*nm)``.
    restraint_k : float, default=60.0
        Quadratic coordinate restraint constant ``k0`` for non-pocket protein side-chain heavy
        atoms in ``kJ/(mol*nm^2)`` (energy term ``k0 * dr^2``).
    backbone_restraint_k : float, default=300.0
        Quadratic coordinate restraint constant ``k0`` for backbone heavy atoms (N, CA, C, O, OXT)
        in ``kJ/(mol*nm^2)``.
    pocket_restraint_k : float, default=180.0
        Quadratic coordinate restraint constant ``k0`` for binding-pocket side-chain heavy atoms
        within ``pocket_radius_angstrom`` of any organic ligand or metal ion, in ``kJ/(mol*nm^2)``.
    ligand_restraint_k : float, default=120.0
        Quadratic coordinate restraint constant ``k0`` for flexible organic heavy atoms in
        ``kJ/(mol*nm^2)``. Ignored when ``ligand_mode='frozen'``.
    metal_restraint_k : float, default=800.0
        Quadratic coordinate restraint constant ``k0`` for monatomic metal/ion centers in
        ``kJ/(mol*nm^2)``.
    planarity_k : float, default=300000.0
        Out-of-plane planarity force constant ``k_oop`` in ``kJ/(mol*nm^2)`` for aromatic rings
        and :math:`sp^2` trigonal centers (corresponding to ~0.02-0.03 A ESD).
    ligand_mode : {'flexible', 'frozen'}, default='flexible'
        ``'flexible'`` co-refines ligands/glycans/cofactors using inferred 3D covalent graph
        restraints; ``'frozen'`` injects zero-mass steric/vdW particles to prevent pocket collapse
        while keeping ligand coordinates strictly fixed.
    stage1_k_scale : float, default=40.0
        Multiplicative heavy-atom restraint stiffening factor during Stage 1 hydrogen/water
        relaxation.
    platform_name : {'auto', 'CUDA', 'OpenCL', 'CPU'}, default='auto'
        OpenMM compute platform selection. ``'auto'`` probes ``CUDA -> OpenCL -> CPU``.
    detect_disulfides : bool, default=True
        If True, invokes ``Topology.createDisulfideBonds`` before hydrogen placement to preserve
        cystine (CYX) bridges.
    adjust_hydrogens_for_xray : bool, default=True
        If True, rescales refined X-H bond lengths to X-ray electron-cloud centroids for direct
        Phenix / MolProbity compatibility. Set False to retain AMBER nuclear X-H bond lengths.
    """

    VERSION: str = __version__

    def __init__(
        self,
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
        stage1_k_scale: float = 40.0,
        platform_name: str = "auto",
        detect_disulfides: bool = True,
        adjust_hydrogens_for_xray: bool = True,
    ) -> None:
        if not _OPENMM_AVAILABLE:
            raise ImportError(
                "OpenMM library is required to instantiate HanjariNebulaEngine_OS. "
                "Install via conda-forge: `conda install -c conda-forge openmm`"
            ) from _OPENMM_IMPORT_ERROR

        mode = str(ligand_mode).strip().lower()
        if mode not in ("flexible", "frozen"):
            raise ValueError(f"ligand_mode must be 'flexible' or 'frozen', got {ligand_mode!r}")
        if int(max_iterations) < 0 or int(stage1_iterations) < 0:
            raise ValueError("max_iterations and stage1_iterations must be non-negative integers.")
        if float(tolerance) <= 0.0:
            raise ValueError(f"tolerance must be positive, got {tolerance!r}")

        self.max_iterations = int(max_iterations)
        self.stage1_iterations = int(stage1_iterations)
        self.tolerance = float(tolerance)
        self.restraint_k = float(restraint_k)
        self.backbone_restraint_k = float(backbone_restraint_k)
        self.pocket_restraint_k = float(pocket_restraint_k)
        self.ligand_restraint_k = float(ligand_restraint_k)
        self.metal_restraint_k = float(metal_restraint_k)
        self.planarity_k = float(planarity_k)
        self.ligand_mode = mode
        self.stage1_k_scale = float(stage1_k_scale)
        self.platform_name = str(platform_name)
        self.detect_disulfides = bool(detect_disulfides)
        self.adjust_hydrogens_for_xray = bool(adjust_hydrogens_for_xray)
        self.forcefield = ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")

    @staticmethod
    def get_target_h_distance_nm(h_atom: Any, parent_atom: Any, current_dist_nm: float) -> float:
        """
        Returns the target X-ray electron-cloud X-H bond length (in nm) for a hydrogen bond pair.

        X-ray crystallography measures electron density centroids rather than proton nuclear
        positions, resulting in systematically shorter apparent X-H bond distances (~0.10-0.15 A
        shorter than neutron/AMBER nuclear lengths) as enforced by MolProbity/Reduce and Phenix.

        References
        ----------
        - Word et al. (1999), *J. Mol. Biol.*, 285(4), 1711-1733. DOI: 10.1006/jmbi.1998.2400
        - Allen & Bruno (2010), *Acta Crystallogr. B*, 66(3), 380-386.
          DOI: 10.1107/S0108768110012048
        - Williams et al. (2018), *Protein Sci.*, 27(1), 293-315. DOI: 10.1002/pro.3330
        """
        heavy_symbol = parent_atom.element.symbol
        parent_name = parent_atom.name.strip()
        h_name = h_atom.name.strip()
        res_name = parent_atom.residue.name.strip().upper()

        if heavy_symbol == "S":
            return 0.1200  # CYS SG-HG = 1.20 A (Reduce / SHELXL thiol standard)
        if heavy_symbol == "N":
            if parent_name == "N" and h_name in ("H1", "H2", "H3"):
                return 0.0960  # N-terminal NH3+ = 0.96 A
            if res_name == "LYS" and parent_name == "NZ":
                return 0.0890  # LYS NZ-HZ = 0.89 A (tetrahedral ammonium)
            return 0.0860  # Peptide amide / guanidinium N-H = 0.86 A
        if heavy_symbol == "C":
            if res_name in AROMATIC_RESIDUES and parent_name in AROMATIC_RING_CARBONS:
                return 0.0930  # Aromatic sp2 C-H = 0.93 A
            return 0.0960  # Aliphatic sp3 C-H = 0.96 A
        if heavy_symbol == "O":
            return 0.0840  # Hydroxyl / water O-H = 0.84 A
        return max(0.01, current_dist_nm - 0.0156)

    def adjust_hydrogens_for_phenix(self, topology: Any, positions: Any) -> Any:
        """
        Rescales covalent X-H bond vectors along their minimized directions to X-ray electron-cloud
        distances for Phenix / MolProbity validation compliance.
        """
        pos_nm = list(positions.value_in_unit(unit.nanometers))
        h_parent_map: Dict[int, Tuple[Any, Any]] = {}
        for bond in topology.bonds():
            a1, a2 = bond.atom1, bond.atom2
            if a1.element is not None and a2.element is not None:
                if a1.element.symbol == "H" and a2.element.symbol != "H":
                    h_parent_map[a1.index] = (a1, a2)
                elif a2.element.symbol == "H" and a1.element.symbol != "H":
                    h_parent_map[a2.index] = (a2, a1)

        for h_idx, (h_atom, parent_atom) in h_parent_map.items():
            p_heavy = np.array(pos_nm[parent_atom.index], dtype=np.float64)
            p_h = np.array(pos_nm[h_idx], dtype=np.float64)
            bond_vector = p_h - p_heavy
            current_dist = float(np.linalg.norm(bond_vector))
            if current_dist < 1e-6:
                continue

            target_dist = self.get_target_h_distance_nm(h_atom, parent_atom, current_dist)
            refined_h_pos = p_heavy + bond_vector * (target_dist / current_dist)
            pos_nm[h_idx] = Vec3(
                float(refined_h_pos[0]),
                float(refined_h_pos[1]),
                float(refined_h_pos[2]),
            )

        return pos_nm * unit.nanometers

    def _create_simulation(self, topology: Any, system: Any) -> Any:
        """Initializes an OpenMM Simulation context with automatic CUDA -> OpenCL -> CPU fallback."""
        if self.platform_name.lower() == "auto":
            candidates = ["CUDA", "OpenCL", "CPU"]
        else:
            candidates = [self.platform_name, "CPU"]

        last_err: Optional[Exception] = None
        for pname in candidates:
            try:
                platform = Platform.getPlatformByName(pname)
                integrator = VerletIntegrator(0.001 * unit.picoseconds)
                sim = Simulation(topology, system, integrator, platform)
                print(f"  🖥️  [NebulaEngine_OS] Active OpenMM Platform: {pname}")
                return sim
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"Failed to initialize any OpenMM platform: {last_err}")

    def _identify_pocket_residues(
        self,
        old_coords_map: Dict[Tuple[int, int, str], Any],
        pocket_coords_angstrom: Optional[Any],
        pocket_radius_angstrom: float,
    ) -> Set[Tuple[int, int]]:
        """
        Identifies protein residues `(chain_idx, res_idx)` having any heavy atom within
        `pocket_radius_angstrom` of ligand or metal coordinates for elevated pocket shielding.
        """
        pocket_res_set: Set[Tuple[int, int]] = set()
        if pocket_coords_angstrom is None or len(pocket_coords_angstrom) == 0:
            return pocket_res_set

        lig_coords_nm = np.asarray(pocket_coords_angstrom, dtype=np.float64) / 10.0
        radius_nm = float(pocket_radius_angstrom) / 10.0

        if cKDTree is not None:
            tree = cKDTree(lig_coords_nm)
            for (c_idx, r_idx, _), pos_nm in old_coords_map.items():
                if (c_idx, r_idx) in pocket_res_set:
                    continue
                dist, _ = tree.query([pos_nm[0], pos_nm[1], pos_nm[2]], k=1)
                if dist <= radius_nm:
                    pocket_res_set.add((c_idx, r_idx))
        else:
            for (c_idx, r_idx, _), pos_nm in old_coords_map.items():
                if (c_idx, r_idx) in pocket_res_set:
                    continue
                p = np.array([pos_nm[0], pos_nm[1], pos_nm[2]], dtype=np.float64)
                if np.min(np.linalg.norm(lig_coords_nm - p, axis=1)) <= radius_nm:
                    pocket_res_set.add((c_idx, r_idx))

        return pocket_res_set

    def _build_cym_variants(
        self,
        topology: Any,
        positions: Any,
        organic_instances: Sequence[Dict[str, Any]],
        metal_ions: Sequence[Dict[str, Any]],
    ) -> Tuple[Optional[List[Optional[str]]], int]:
        """
        Detects internal CYS residues coordinating thiophilic metals (Zn/Fe/Cu/Cd/Hg/Co/Ni <= 2.85 A)
        or covalently bound to organic warheads (<= 2.25 A) and assigns Amber's deprotonated ``CYM``
        residue template so ``addHydrogens`` never places a clashing ``HG`` proton onto the metal
        or covalent warhead. Disulfide-bridged ``CYX`` residues are never overridden.
        """
        coord_metals = [
            np.asarray(m["xyz"], dtype=np.float64)
            for m in metal_ions
            if str(m["el"]).strip().upper() in CYM_COORD_METALS
        ]
        org_coords = [
            np.asarray(a["xyz"], dtype=np.float64)
            for inst in organic_instances
            for a in inst.get("atoms", [])
        ]
        if not coord_metals and not org_coords:
            return None, 0

        # Identify disulfide-bonded CYS SG atoms so CYX templates remain untouched
        ss_bonded_atoms: Set[int] = set()
        for b in topology.bonds():
            if b.atom1.name.strip() == "SG" and b.atom2.name.strip() == "SG":
                ss_bonded_atoms.add(b.atom1.index)
                ss_bonded_atoms.add(b.atom2.index)

        pos_nm = positions.value_in_unit(unit.nanometers)
        metal_arr = np.array(coord_metals, dtype=np.float64) if coord_metals else None
        org_arr = np.array(org_coords, dtype=np.float64) if org_coords else None

        variants: List[Optional[str]] = []
        n_cym = 0
        for chain in topology.chains():
            chain_res = list(chain.residues())
            n_res = len(chain_res)
            for r_idx, res in enumerate(chain_res):
                chosen: Optional[str] = None
                # Restrict CYM assignment to non-terminal CYS (NCYM/CCYM may not exist in ff14SB XML)
                if res.name.strip().upper() == "CYS" and 0 < r_idx < (n_res - 1):
                    sg_atom = next((a for a in res.atoms() if a.name.strip() == "SG"), None)
                    if sg_atom is not None and sg_atom.index not in ss_bonded_atoms:
                        sg_ang = np.array(pos_nm[sg_atom.index], dtype=np.float64) * 10.0
                        is_metal_bound = (
                            metal_arr is not None
                            and float(np.min(np.linalg.norm(metal_arr - sg_ang, axis=1))) <= 2.85
                        )
                        is_cov_lig_bound = (
                            org_arr is not None
                            and float(np.min(np.linalg.norm(org_arr - sg_ang, axis=1))) <= 2.25
                        )
                        if is_metal_bound or is_cov_lig_bound:
                            chosen = "CYM"
                            n_cym += 1
                variants.append(chosen)

        return (variants if n_cym > 0 else None), n_cym

    def _inject_universal_organics_and_metals(
        self,
        topology: Any,
        system: Any,
        positions_list: List[Any],
        restraint_force: Any,
        organic_instances: Sequence[Dict[str, Any]],
        metal_ions: Sequence[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int, int, int, int]:
        """
        Injects all non-standard organic clusters and monatomic metals directly into the OpenMM
        ``System`` without requiring external force-field XML or ``.cif`` restraint dictionaries.

        For each covalently unified cluster:
          - Appends particles to ``System`` and ``NonbondedForce`` (mass=0 in ``frozen`` mode).
          - Injects harmonic bonds (250,000 kJ/mol/nm^2), angles (1,500 kJ/mol/rad^2), and
            scale-invariant normalized point-to-plane restraints (``planarity_k``).
          - Applies 1-2/1-3 nonbonded exclusions and 0.5-scaled 1-4 Lennard-Jones/Coulomb
            interactions (OPLS-style gentle 1-4 scaling for heuristic charges).
          - Detects covalent links between protein heavy atoms and cluster atoms (e.g., CYS:SG
            covalent warheads, ASN:ND2-NAG:C1 N-glycans, backbone PTM links) and injects harmonic
            interface bonds plus 1-2 and 1-3 exclusions (including attached protein hydrogens).
        """
        nb_force = None
        bond_force = None
        angle_force = None
        for force in system.getForces():
            if isinstance(force, mm.NonbondedForce):
                nb_force = force
            elif isinstance(force, mm.HarmonicBondForce):
                bond_force = force
            elif isinstance(force, mm.HarmonicAngleForce):
                angle_force = force

        if nb_force is None:
            raise RuntimeError("OpenMM System missing NonbondedForce.")
        if bond_force is None:
            bond_force = mm.HarmonicBondForce()
            system.addForce(bond_force)
        if angle_force is None:
            angle_force = mm.HarmonicAngleForce()
            system.addForce(angle_force)

        # Scale-invariant normalized point-to-plane distance squared: E = 0.5 * k_oop * d_oop^2
        # where d_oop = ((r1 - r2) . n) / |n| and n = (r3 - r2) x (r4 - r2).
        # Normalizing by |n|^2 makes the restoring force strictly independent of neighbor bond lengths.
        planarity_force = mm.CustomCompoundBondForce(
            4,
            "0.5*k_oop*(((x1-x2)*nx + (y1-y2)*ny + (z1-z2)*nz)^2) / (nx*nx + ny*ny + nz*nz + 1e-12);"
            "nx = (y3-y2)*(z4-z2) - (z3-z2)*(y4-y2);"
            "ny = (z3-z2)*(x4-x2) - (x3-x2)*(z4-z2);"
            "nz = (x3-x2)*(y4-y2) - (y3-y2)*(x4-x2)",
        )
        planarity_force.addGlobalParameter("k_oop", self.planarity_k)

        added_exceptions: Set[Tuple[int, int]] = set()

        def safe_add_exception(a: int, b: int, q_prod: Any, sig: Any, eps: Any) -> None:
            if a == b:
                return
            key = (a, b) if a < b else (b, a)
            if key in added_exceptions:
                return
            added_exceptions.add(key)
            nb_force.addException(a, b, q_prod, sig, eps, replace=True)

        # Precompute protein heavy-atom adjacency & coordinates for covalent link perception
        prot_adj: Dict[int, Set[int]] = defaultdict(set)
        for bond in topology.bonds():
            i1, i2 = bond.atom1.index, bond.atom2.index
            prot_adj[i1].add(i2)
            prot_adj[i2].add(i1)

        prot_heavy_indices: List[int] = []
        prot_heavy_els: List[str] = []
        prot_heavy_xyz_ang: List[List[float]] = []
        for atom in topology.atoms():
            if atom.residue.name.strip().upper() == "HOH":
                continue
            if atom.element is None or atom.element.symbol == "H":
                continue
            p_nm = positions_list[atom.index]
            prot_heavy_indices.append(atom.index)
            prot_heavy_els.append(atom.element.symbol.strip().upper())
            prot_heavy_xyz_ang.append([p_nm[0] * 10.0, p_nm[1] * 10.0, p_nm[2] * 10.0])

        prot_heavy_arr = (
            np.array(prot_heavy_xyz_ang, dtype=np.float64)
            if prot_heavy_xyz_ang
            else np.zeros((0, 3), dtype=np.float64)
        )
        prot_tree = (
            cKDTree(prot_heavy_arr)
            if (cKDTree is not None and len(prot_heavy_arr) > 0)
            else None
        )

        is_frozen = self.ligand_mode == "frozen"
        # Crystallographic restraint stiffness (cf. Engh & Huber, 1991):
        # k_bond = 250,000 kJ/(mol*nm^2) -> ~0.020 A ESD; k_angle = 1,500 kJ/(mol*rad^2) -> ~2.3 deg ESD
        k_bond_kj = 250000.0
        k_angle_kj = 1500.0

        # Cluster covalently linked heterogen residues (e.g., NAG-NAG-BMA glycan trees)
        clusters = _cluster_covalent_organic_instances(organic_instances)

        organic_particle_maps: List[Dict[str, Any]] = []
        total_lig_atoms = 0
        total_lig_bonds = 0
        total_planar_centers = 0
        total_prot_cov_links = 0

        for cluster in clusters:
            combined_atoms: List[Dict[str, Any]] = []
            atom_owner_map: List[Tuple[int, int]] = []  # (inst_idx, local_atom_idx)
            for inst_idx in cluster:
                inst = organic_instances[inst_idx]
                for local_idx, atom_rec in enumerate(inst.get("atoms", [])):
                    combined_atoms.append(atom_rec)
                    atom_owner_map.append((inst_idx, local_idx))

            if not combined_atoms:
                continue

            topo_graph = build_covalent_graph_and_topology(combined_atoms)
            charges = topo_graph["charges"]
            comb_to_sys: Dict[int, int] = {}
            per_inst_l2s: Dict[int, Dict[int, int]] = defaultdict(dict)

            for c_idx, atom_rec in enumerate(combined_atoms):
                el_up = str(atom_rec["el"]).strip().upper()
                mass_da = 0.0 if is_frozen else ATOMIC_MASS_DA.get(el_up, 12.011)
                sigma_nm, eps_kj = ELEMENT_LJ_PARAMS.get(el_up, (0.3400, 0.360))
                q_e = 0.0 if is_frozen else charges[c_idx]

                p_idx = system.addParticle(mass_da * unit.dalton)
                nb_idx = nb_force.addParticle(
                    q_e * unit.elementary_charge,
                    sigma_nm * unit.nanometers,
                    eps_kj * unit.kilojoules_per_mole,
                )
                assert p_idx == nb_idx

                xyz_ang = np.asarray(atom_rec["xyz"], dtype=np.float64)
                x_nm = float(xyz_ang[0]) / 10.0
                y_nm = float(xyz_ang[1]) / 10.0
                z_nm = float(xyz_ang[2]) / 10.0
                positions_list.append(Vec3(x_nm, y_nm, z_nm))
                comb_to_sys[c_idx] = p_idx

                inst_idx, local_idx = atom_owner_map[c_idx]
                per_inst_l2s[inst_idx][local_idx] = p_idx
                total_lig_atoms += 1

                if not is_frozen and self.ligand_restraint_k > 0.0:
                    restraint_force.addParticle(
                        p_idx, [self.ligand_restraint_k, x_nm, y_nm, z_nm]
                    )

            if not is_frozen:
                for i, j, ideal_dist_nm in topo_graph["bonds"]:
                    bond_force.addBond(
                        comb_to_sys[i],
                        comb_to_sys[j],
                        ideal_dist_nm * unit.nanometers,
                        k_bond_kj * unit.kilojoules_per_mole / unit.nanometer**2,
                    )
                    total_lig_bonds += 1

                for u, c, w, ang_rad in topo_graph["angles"]:
                    angle_force.addAngle(
                        comb_to_sys[u],
                        comb_to_sys[c],
                        comb_to_sys[w],
                        ang_rad * unit.radian,
                        k_angle_kj * unit.kilojoules_per_mole / unit.radian**2,
                    )

                for c, n1, n2, n3 in topo_graph["planar_impropers"]:
                    planarity_force.addBond(
                        [comb_to_sys[c], comb_to_sys[n1], comb_to_sys[n2], comb_to_sys[n3]],
                        [],
                    )
                    total_planar_centers += 1

            # Intra-cluster nonbonded exclusions and 0.5-scaled 1-4 Lorentz-Berthelot interactions
            n_comb = len(combined_atoms)
            if is_frozen:
                for i in range(n_comb):
                    for j in range(i + 1, n_comb):
                        safe_add_exception(comb_to_sys[i], comb_to_sys[j], 0.0, 0.1, 0.0)
            else:
                for i, j in topo_graph["pairs_12_13"]:
                    safe_add_exception(comb_to_sys[i], comb_to_sys[j], 0.0, 0.1, 0.0)
                for i, j in topo_graph["pairs_14"]:
                    el_i = str(combined_atoms[i]["el"]).strip().upper()
                    el_j = str(combined_atoms[j]["el"]).strip().upper()
                    sig_i, eps_i = ELEMENT_LJ_PARAMS.get(el_i, (0.3400, 0.360))
                    sig_j, eps_j = ELEMENT_LJ_PARAMS.get(el_j, (0.3400, 0.360))
                    sig_14 = 0.5 * (sig_i + sig_j)
                    eps_14 = 0.5 * np.sqrt(eps_i * eps_j)
                    q_prod_14 = 0.5 * charges[i] * charges[j]
                    safe_add_exception(
                        comb_to_sys[i],
                        comb_to_sys[j],
                        q_prod_14,
                        sig_14 * unit.nanometers,
                        eps_14 * unit.kilojoules_per_mole,
                    )

            # Detect protein-organic covalent links (e.g., covalent Cys warhead, N/O-glycan, PTM)
            if len(prot_heavy_arr) > 0:
                for c_idx, atom_rec in enumerate(combined_atoms):
                    el_o = str(atom_rec["el"]).strip().upper()
                    if el_o in METAL_ELEMENTS:
                        continue
                    r_o = COV_RADII_ANG.get(el_o, 0.80)
                    xyz_o = np.asarray(atom_rec["xyz"], dtype=np.float64)
                    if prot_tree is not None:
                        cand_p_idxs = prot_tree.query_ball_point(xyz_o, r=2.35)
                    else:
                        dists_p = np.linalg.norm(prot_heavy_arr - xyz_o, axis=1)
                        cand_p_idxs = np.where(dists_p <= 2.35)[0].tolist()

                    for p_local_idx in cand_p_idxs:
                        el_p = prot_heavy_els[p_local_idx]
                        r_p = COV_RADII_ANG.get(el_p, 0.80)
                        dist_po = float(np.linalg.norm(prot_heavy_arr[p_local_idx] - xyz_o))
                        if 0.85 <= dist_po <= (r_o + r_p + 0.40):
                            prot_sys_idx = prot_heavy_indices[p_local_idx]
                            org_sys_idx = comb_to_sys[c_idx]
                            min_b = max(1.05, 0.74 * (r_o + r_p))
                            max_b = min(2.40, 1.25 * (r_o + r_p))
                            ideal_po_nm = float(np.clip(dist_po, min_b, max_b)) / 10.0

                            if not is_frozen:
                                bond_force.addBond(
                                    prot_sys_idx,
                                    org_sys_idx,
                                    ideal_po_nm * unit.nanometers,
                                    k_bond_kj * unit.kilojoules_per_mole / unit.nanometer**2,
                                )

                            # 1-2 exclusion (prot <-> org)
                            safe_add_exception(prot_sys_idx, org_sys_idx, 0.0, 0.1, 0.0)
                            # 1-3 exclusions: org <-> protein neighbors (including attached H)
                            for p_nb in prot_adj[prot_sys_idx]:
                                safe_add_exception(p_nb, org_sys_idx, 0.0, 0.1, 0.0)
                            # 1-3 exclusions: prot <-> organic neighbors
                            for o_nb in topo_graph["adj"][c_idx]:
                                safe_add_exception(prot_sys_idx, comb_to_sys[o_nb], 0.0, 0.1, 0.0)
                            total_prot_cov_links += 1

            for inst_idx in cluster:
                organic_particle_maps.append({
                    "instance": organic_instances[inst_idx],
                    "local_to_sys": per_inst_l2s[inst_idx],
                })

        if planarity_force.getNumBonds() > 0:
            system.addForce(planarity_force)

        # Inject monatomic metals & ions with TIP3P-compatible LJ parameters & formal charges
        metal_particle_maps: List[Dict[str, Any]] = []
        for m_rec in metal_ions:
            el_up = str(m_rec["el"]).strip().upper()
            res_up = str(m_rec.get("resname", el_up)).strip().upper()
            mass_da = ATOMIC_MASS_DA.get(el_up, 65.38)
            sigma_nm, eps_kj = ELEMENT_LJ_PARAMS.get(el_up, (0.2500, 0.050))
            q_formal = METAL_FORMAL_CHARGES.get(res_up, METAL_FORMAL_CHARGES.get(el_up, 2.0))

            p_idx = system.addParticle(mass_da * unit.dalton)
            nb_idx = nb_force.addParticle(
                q_formal * unit.elementary_charge,
                sigma_nm * unit.nanometers,
                eps_kj * unit.kilojoules_per_mole,
            )
            assert p_idx == nb_idx

            m_xyz = np.asarray(m_rec["xyz"], dtype=np.float64)
            x_nm = float(m_xyz[0]) / 10.0
            y_nm = float(m_xyz[1]) / 10.0
            z_nm = float(m_xyz[2]) / 10.0
            positions_list.append(Vec3(x_nm, y_nm, z_nm))
            if self.metal_restraint_k > 0.0:
                restraint_force.addParticle(p_idx, [self.metal_restraint_k, x_nm, y_nm, z_nm])

            metal_particle_maps.append({
                "metal": m_rec,
                "particle_idx": p_idx,
            })

        return (
            organic_particle_maps,
            metal_particle_maps,
            total_lig_atoms,
            total_lig_bonds,
            total_planar_centers,
            len(clusters),
            total_prot_cov_links,
        )

    def minimize_structure(
        self,
        input_path: str,
        output_path: str,
        pocket_coords_angstrom: Optional[Any] = None,
        pocket_radius_angstrom: float = 4.5,
        ligand_steric_atoms: Optional[Sequence[Tuple[str, float, float, float]]] = None,
        organic_instances: Optional[List[Dict[str, Any]]] = None,
        metal_ions: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """
        Performs two-stage L-BFGS physical co-refinement on a protein (+ optional solvent) file
        together with injected organic heterogens and monatomic metals.

        Updated Cartesian coordinates (in Angstroms) for all injected organic instances and metals
        are written back in-place under each entry's ``"refined_xyz_ang"`` key.

        Parameters
        ----------
        input_path : str
            Path to the sanitized protein (or hydrated protein) input file (``.pdb`` or ``.cif``).
        output_path : str
            Destination path for the refined protein/solvent structure (``.pdb`` or ``.cif``).
        pocket_coords_angstrom : array-like of shape (M, 3), optional
            Reference coordinates in Angstroms used to define binding-pocket shielding residues.
            Defaults to the union of all injected organic and metal heavy-atom coordinates.
        pocket_radius_angstrom : float, default=4.5
            Heavy-atom distance cutoff (in Angstroms) defining binding-pocket side chains.
        ligand_steric_atoms : sequence of (el, x, y, z), optional
            Legacy v2.x steric-atom input format, automatically upgraded to ``organic_instances``.
        organic_instances : list of dict, optional
            Parsed heterogen instances (ligands, glycans, PTMs, cofactors, nucleic acids).
        metal_ions : list of dict, optional
            Parsed monatomic metal/ion records.

        Returns
        -------
        str
            The written ``output_path``.
        """
        print(
            f"[NebulaEngine_OS v{self.VERSION}] Starting Universal physical refinement "
            f"(ligand_mode={self.ligand_mode}, Input: {os.path.basename(input_path)})"
        )

        # Backward-compatibility bridge for legacy v2.x ligand_steric_atoms callers
        if organic_instances is None and ligand_steric_atoms:
            organic_instances = [{
                "comp_id": "LIG",
                "atoms": [
                    {
                        "name": f"A{i+1}",
                        "el": str(el).strip().upper(),
                        "xyz": np.array([x, y, z], dtype=np.float64),
                    }
                    for i, (el, x, y, z) in enumerate(ligand_steric_atoms)
                ],
            }]

        organic_instances = organic_instances or []
        metal_ions = metal_ions or []

        ext = os.path.splitext(input_path)[-1].lower()
        structure_obj = PDBxFile(input_path) if ext in (".cif", ".mmcif") else PDBFile(input_path)
        old_topology = structure_obj.topology
        old_pos_nm = structure_obj.positions.value_in_unit(unit.nanometers)

        # Altloc restraint guard: record only the first conformer matching new_positions
        old_coords_map: Dict[Tuple[int, int, str], Any] = {}
        for chain_idx, old_chain in enumerate(old_topology.chains()):
            for res_idx, old_res in enumerate(old_chain.residues()):
                for old_atom in old_res.atoms():
                    if (
                        old_atom.element is not None
                        and old_atom.element.symbol != "H"
                        and old_res.name != "HOH"
                    ):
                        key = (chain_idx, res_idx, old_atom.name.strip())
                        if key not in old_coords_map:
                            old_coords_map[key] = old_pos_nm[old_atom.index]

        print("  🧹 [NebulaGuard] Sanitizing topology and rebuilding representation...")
        new_topology = Topology()
        new_positions: List[Any] = []
        atom_mapping: Dict[Any, Any] = {}

        used_chain_ids: Set[str] = set()
        available_letters = (
            list(string.ascii_uppercase)
            + list(string.ascii_lowercase)
            + [f"C{i}" for i in range(1, 100)]
        )
        letter_idx = 0

        for old_chain in old_topology.chains():
            proposed_id = old_chain.id.strip() if (old_chain.id and old_chain.id.strip()) else "A"
            if proposed_id in used_chain_ids:
                while letter_idx < len(available_letters):
                    candidate = available_letters[letter_idx]
                    letter_idx += 1
                    if candidate not in used_chain_ids:
                        proposed_id = candidate
                        break

            used_chain_ids.add(proposed_id)
            new_chain = new_topology.addChain(proposed_id)

            for old_res in old_chain.residues():
                new_res = new_topology.addResidue(old_res.name, new_chain, old_res.id)
                seen_atoms: Dict[str, Any] = {}
                for old_atom in old_res.atoms():
                    # Strip stale protein hydrogens so OpenMM rebuilds canonical ff14SB geometry;
                    # preserve explicit TIP3P water hydrogens.
                    if (
                        old_atom.element is not None
                        and old_atom.element.symbol == "H"
                        and old_res.name != "HOH"
                    ):
                        continue
                    atom_key = old_atom.name.strip()
                    if atom_key not in seen_atoms:
                        new_atom = new_topology.addAtom(old_atom.name, old_atom.element, new_res)
                        atom_mapping[old_atom] = new_atom
                        new_positions.append(old_pos_nm[old_atom.index])
                        seen_atoms[atom_key] = new_atom
                    else:
                        atom_mapping[old_atom] = seen_atoms[atom_key]

        existing_new_bonds: Set[Tuple[int, int]] = set()
        for old_bond in old_topology.bonds():
            a1 = atom_mapping.get(old_bond.atom1)
            a2 = atom_mapping.get(old_bond.atom2)
            if a1 is not None and a2 is not None and a1 != a2:
                id1, id2 = min(a1.index, a2.index), max(a1.index, a2.index)
                if (id1, id2) not in existing_new_bonds:
                    new_topology.addBond(a1, a2)
                    existing_new_bonds.add((id1, id2))

        modeller = Modeller(new_topology, new_positions * unit.nanometers)

        if self.detect_disulfides:
            try:
                before_bonds = modeller.topology.getNumBonds()
                modeller.topology.createDisulfideBonds(modeller.positions)
                added_ss = modeller.topology.getNumBonds() - before_bonds
                if added_ss > 0:
                    print(f"  🔗 [NebulaGuard] Detected and preserved {added_ss} disulfide bond(s).")
            except Exception as exc:
                print(f"  ⚠️  [NebulaGuard] Disulfide detection skipped: {exc}")

        # Protect metal-coordinating (e.g., Zn-finger) and covalent-ligand CYS via CYM variant
        cym_variants, n_cym = self._build_cym_variants(
            modeller.topology, modeller.positions, organic_instances, metal_ions
        )
        if cym_variants is not None:
            try:
                modeller.addHydrogens(forcefield=self.forcefield, variants=cym_variants)
                print(
                    f"  🛡️  [Metal/CovGuard] Assigned deprotonated CYM to {n_cym} "
                    f"metal/ligand-bound CYS residue(s)."
                )
            except Exception as exc:
                print(f"  ⚠️  [Metal/CovGuard] CYM variant fallback to default protonation ({exc}).")
                modeller.addHydrogens(forcefield=self.forcefield)
        else:
            modeller.addHydrogens(forcefield=self.forcefield)

        n_real_atoms = modeller.topology.getNumAtoms()

        system = self.forcefield.createSystem(
            modeller.topology,
            nonbondedMethod=CutoffNonPeriodic,
            nonbondedCutoff=1.2 * unit.nanometers,
            constraints=None,
        )

        if pocket_coords_angstrom is None:
            all_het_xyz: List[np.ndarray] = []
            for inst in organic_instances:
                for a in inst.get("atoms", []):
                    all_het_xyz.append(np.asarray(a["xyz"], dtype=np.float64))
            for m_rec in metal_ions:
                all_het_xyz.append(np.asarray(m_rec["xyz"], dtype=np.float64))
            if all_het_xyz:
                pocket_coords_angstrom = np.array(all_het_xyz, dtype=np.float64)

        pocket_res_set = self._identify_pocket_residues(
            old_coords_map,
            pocket_coords_angstrom,
            pocket_radius_angstrom,
        )

        # Hierarchical quadratic positional restraints: E_pos = k_scale * k0 * ||r - r0||^2
        restraint_force = mm.CustomExternalForce("k_scale*k0*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint_force.addGlobalParameter("k_scale", 1.0)
        restraint_force.addPerParticleParameter("k0")
        restraint_force.addPerParticleParameter("x0")
        restraint_force.addPerParticleParameter("y0")
        restraint_force.addPerParticleParameter("z0")

        for final_chain_idx, final_chain in enumerate(modeller.topology.chains()):
            for final_res_idx, final_res in enumerate(final_chain.residues()):
                is_pocket = (final_chain_idx, final_res_idx) in pocket_res_set
                for final_atom in final_res.atoms():
                    if (
                        final_atom.element is not None
                        and final_atom.element.symbol != "H"
                        and final_res.name != "HOH"
                    ):
                        atom_nm = final_atom.name.strip()
                        match_key = (final_chain_idx, final_res_idx, atom_nm)
                        if match_key in old_coords_map:
                            pos0 = old_coords_map[match_key]
                            if atom_nm in BACKBONE_HEAVY_ATOMS:
                                k0 = self.backbone_restraint_k
                            elif is_pocket:
                                k0 = self.pocket_restraint_k
                            else:
                                k0 = self.restraint_k
                            restraint_force.addParticle(
                                final_atom.index,
                                [k0, float(pos0[0]), float(pos0[1]), float(pos0[2])],
                            )

        sim_positions_nm = list(modeller.positions.value_in_unit(unit.nanometers))
        (
            org_maps,
            metal_maps,
            total_lig_atoms,
            total_lig_bonds,
            total_planar_centers,
            n_clusters,
            n_prot_cov_links,
        ) = self._inject_universal_organics_and_metals(
            modeller.topology,
            system,
            sim_positions_nm,
            restraint_force,
            organic_instances,
            metal_ions,
        )

        has_restraints = restraint_force.getNumParticles() > 0
        if has_restraints:
            system.addForce(restraint_force)

        if total_lig_atoms > 0 or len(metal_ions) > 0:
            print(
                f"  🧬 [UniversalOrganic] Mode={self.ligand_mode.upper()} | "
                f"Instances={len(organic_instances)} (CovalentClusters={n_clusters}, "
                f"{total_lig_atoms} atoms, {total_lig_bonds} bonds, "
                f"{total_planar_centers} planar centers, Prot-Org Links={n_prot_cov_links}) | "
                f"Metals/Ions={len(metal_ions)} | PocketShield={len(pocket_res_set)} residues"
            )

        sim = self._create_simulation(modeller.topology, system)
        sim.context.setPositions(sim_positions_nm * unit.nanometers)

        # Stage 1: Heavy-atom locked L-BFGS to optimize hydrogens and explicit hydration shell
        if has_restraints and self.stage1_iterations > 0 and self.stage1_k_scale > 1.0:
            print(
                f"  ⚡ [Stage 1/2] Relaxing hydrogens & hydration shell "
                f"(Heavy-atom lock x{self.stage1_k_scale:.0f}, max_iter={self.stage1_iterations})..."
            )
            sim.context.setParameter("k_scale", self.stage1_k_scale)
            LocalEnergyMinimizer.minimize(sim.context, self.tolerance, self.stage1_iterations)

        # Stage 2: Full all-atom L-BFGS co-refinement under hierarchical physical restraints
        if has_restraints:
            sim.context.setParameter("k_scale", 1.0)
        print(
            f"  ⚡ [Stage 2/2] Running L-BFGS co-refinement "
            f"(backbone_k={self.backbone_restraint_k:.0f}, sidechain_k={self.restraint_k:.0f}, "
            f"lig_k={self.ligand_restraint_k:.0f}, tol={self.tolerance:.1f}, "
            f"max_iter={self.max_iterations})..."
        )
        LocalEnergyMinimizer.minimize(sim.context, self.tolerance, self.max_iterations)

        state = sim.context.getState(getPositions=True)
        all_final_pos_nm = state.getPositions().value_in_unit(unit.nanometers)

        # Extract co-refined organic & metal coordinates back to Angstroms
        for entry in org_maps:
            inst = entry["instance"]
            l2s = entry["local_to_sys"]
            refined_list = []
            for local_idx in range(len(inst["atoms"])):
                p_nm = all_final_pos_nm[l2s[local_idx]]
                refined_list.append(
                    np.array([p_nm[0] * 10.0, p_nm[1] * 10.0, p_nm[2] * 10.0], dtype=np.float64)
                )
            inst["refined_xyz_ang"] = refined_list

        for entry in metal_maps:
            p_nm = all_final_pos_nm[entry["particle_idx"]]
            entry["metal"]["refined_xyz_ang"] = np.array(
                [p_nm[0] * 10.0, p_nm[1] * 10.0, p_nm[2] * 10.0], dtype=np.float64
            )

        refined_real_positions = state.getPositions()[:n_real_atoms]
        if self.adjust_hydrogens_for_xray:
            export_positions = self.adjust_hydrogens_for_phenix(
                modeller.topology, refined_real_positions
            )
        else:
            export_positions = refined_real_positions

        out_ext = os.path.splitext(output_path)[-1].lower()
        if out_ext == ".pdb":
            with open(output_path, "w", encoding="utf-8") as f:
                PDBFile.writeFile(modeller.topology, export_positions, f, keepIds=True)
        else:
            with open(output_path, "w", encoding="utf-8") as f:
                PDBxFile.writeFile(modeller.topology, export_positions, f)

            print("  🎯 [NebulaGuard] Aligning mmCIF metadata layout...")
            with open(output_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

            columns: Dict[str, int] = {}
            header_idx = 0
            for line in lines:
                stripped = line.strip()
                if stripped.startswith("_atom_site."):
                    columns[stripped] = header_idx
                    header_idx += 1
                elif stripped.startswith(("ATOM ", "HETATM ")):
                    break
                elif stripped == "loop_":
                    header_idx = 0
                    columns = {}

            occ_idx = columns.get("_atom_site.occupancy", 13)
            b_idx = columns.get("_atom_site.B_iso_or_equiv", 14)

            patched_lines: List[str] = []
            for line in lines:
                if line.startswith(("ATOM ", "HETATM ")):
                    tokens = line.split()
                    if len(tokens) > max(occ_idx, b_idx):
                        tokens[occ_idx] = "1.00"
                        tokens[b_idx] = "20.00"
                        line = " ".join(tokens) + "\n"
                patched_lines.append(line)

            with open(output_path, "w", encoding="utf-8") as f:
                f.writelines(patched_lines)

        print(
            f"[NebulaEngine_OS v{self.VERSION}] Physical refinement completed. "
            f"Output file: {output_path}"
        )
        return output_path
