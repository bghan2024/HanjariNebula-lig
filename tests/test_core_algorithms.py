# -*- coding: utf-8 -*-
"""
Automated unit test suite for HanjariNebula Engine OS Suite core algorithms.

Validates topology perception, covalent clustering, planarity vs. 3D-cage selectivity,
organometallic coordination, charge neutrality, Kabsch superposition RMSD, heterogen
classification, chain/ligand ID allocation, and CLI argument parsing without requiring
GPU/OpenMM runtime execution.
"""

import os
import sys
import unittest
import numpy as np

# Ensure repository root is importable regardless of working directory
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from HanjariNebulaEngine_OS_v3 import (
    COV_RADII_ANG,
    ELEMENT_LJ_PARAMS,
    MAX_VALENCE,
    METAL_ELEMENTS,
    PAULING_EN,
    _cluster_covalent_organic_instances,
    build_covalent_graph_and_topology,
)
from HanjariFold2_CosmicDistiller_OS_v8 import (
    _allocate_unique_ligand_comp_id,
    classify_heterogen_category,
    kabsch_rmsd,
    parse_args,
    pick_unused_chain_id,
)


def _make_benzene_atoms(z_offset: float = 0.0):
    """Regular planar benzene ring (C-C = 1.40 A)."""
    r = 1.40
    atoms = []
    for k in range(6):
        ang = np.deg2rad(60.0 * k)
        atoms.append({
            "name": f"C{k + 1}",
            "el": "C",
            "xyz": np.array([r * np.cos(ang), r * np.sin(ang), z_offset], dtype=np.float64),
        })
    return atoms


def _make_cubane_atoms():
    """3D strained aliphatic cubane carbon cage (C-C = 1.56 A)."""
    a = 1.56
    coords = [
        (0, 0, 0), (a, 0, 0), (a, a, 0), (0, a, 0),
        (0, 0, a), (a, 0, a), (a, a, a), (0, a, a),
    ]
    return [
        {"name": f"C{i + 1}", "el": "C", "xyz": np.array(c, dtype=np.float64)}
        for i, c in enumerate(coords)
    ]


class TestCovalentGraphAndTopology(unittest.TestCase):
    """Tests for HanjariNebulaEngine_OS_v3.build_covalent_graph_and_topology."""

    def test_benzene_planarity_bonds_exclusions_and_neutrality(self):
        topo = build_covalent_graph_and_topology(_make_benzene_atoms())
        self.assertEqual(len(topo["bonds"]), 6)
        self.assertEqual(len(topo["angles"]), 6)
        # All 6 ring carbons should receive planar improper quadruples with 4 distinct atoms
        self.assertEqual(len(topo["planar_impropers"]), 6)
        for quad in topo["planar_impropers"]:
            self.assertEqual(len(set(quad)), 4, f"Duplicate atom index in planar quad: {quad}")
        # Disjoint 1-2/1-3 vs 1-4 sets: 6 (1-2) + 6 (1-3) = 12; 3 (1-4) para pairs
        self.assertEqual(len(topo["pairs_12_13"]), 12)
        self.assertEqual(len(topo["pairs_14"]), 3)
        self.assertTrue(topo["pairs_12_13"].isdisjoint(topo["pairs_14"]))
        self.assertAlmostEqual(sum(topo["charges"]), 0.0, places=12)

    def test_cubane_3d_cage_is_not_flattened(self):
        topo = build_covalent_graph_and_topology(_make_cubane_atoms())
        self.assertEqual(len(topo["bonds"]), 12)
        # Cubane has 90-degree corners (sum = 270 deg) -> zero sp2 centers, zero planar impropers
        self.assertEqual(len(topo["sp2_trigonal_centers"]), 0)
        self.assertEqual(len(topo["planar_impropers"]), 0)

    def test_acyclic_amide_sp2_center_and_charge_neutrality(self):
        # Planar formamide-like fragment: O=C(C)-N with 120 deg angles around central C
        atoms = [
            {"name": "C0", "el": "C", "xyz": np.array([0.0, 0.0, 0.0])},
            {"name": "O1", "el": "O", "xyz": np.array([1.23, 0.0, 0.0])},
            {"name": "N2", "el": "N", "xyz": np.array([-0.67, 1.16, 0.0])},
            {"name": "C3", "el": "C", "xyz": np.array([-0.76, -1.32, 0.0])},
        ]
        topo = build_covalent_graph_and_topology(atoms)
        self.assertEqual(len(topo["bonds"]), 3)
        self.assertIn(0, topo["sp2_trigonal_centers"])
        self.assertEqual(len(topo["planar_impropers"]), 1)
        self.assertEqual(len(set(topo["planar_impropers"][0])), 4)
        # Charge neutrality & physically sensible polarity (O negative, carbonyl C positive)
        self.assertAlmostEqual(sum(topo["charges"]), 0.0, places=12)
        self.assertGreater(topo["charges"][0], 0.0)
        self.assertLess(topo["charges"][1], 0.0)

    def test_organometallic_heme_fe_n_coordination(self):
        # Square-planar FeN4 porphyrin core (Fe-N = 2.02 A)
        atoms = [
            {"name": "FE", "el": "FE", "xyz": np.array([0.0, 0.0, 0.0])},
            {"name": "NA", "el": "N", "xyz": np.array([2.02, 0.0, 0.0])},
            {"name": "NB", "el": "N", "xyz": np.array([-2.02, 0.0, 0.0])},
            {"name": "NC", "el": "N", "xyz": np.array([0.0, 2.02, 0.0])},
            {"name": "ND", "el": "N", "xyz": np.array([0.0, -2.02, 0.0])},
        ]
        topo = build_covalent_graph_and_topology(atoms)
        self.assertEqual(len(topo["bonds"]), 4)
        self.assertEqual(len(topo["adj"][0]), 4)
        self.assertAlmostEqual(sum(topo["charges"]), 0.0, places=12)

    def test_element_tables_consistency(self):
        # Every metal in METAL_ELEMENTS must have radii, valence, LJ, and electronegativity
        for el in METAL_ELEMENTS:
            self.assertIn(el, COV_RADII_ANG, f"Missing COV_RADII_ANG for {el}")
            self.assertIn(el, MAX_VALENCE, f"Missing MAX_VALENCE for {el}")
            self.assertIn(el, ELEMENT_LJ_PARAMS, f"Missing ELEMENT_LJ_PARAMS for {el}")
            self.assertIn(el, PAULING_EN, f"Missing PAULING_EN for {el}")


class TestCovalentClustering(unittest.TestCase):
    """Tests for inter-instance Union-Find covalent clustering (glycans vs separate ligands)."""

    def test_glycan_disaccharide_merges_while_distant_ligand_stays_separate(self):
        nag1 = {"comp_id": "NAG", "atoms": [{"el": "C", "xyz": np.array([0.0, 0.0, 0.0])}]}
        nag2 = {"comp_id": "NAG", "atoms": [{"el": "O", "xyz": np.array([1.42, 0.0, 0.0])}]}
        distant_lig = {"comp_id": "LIG", "atoms": [{"el": "C", "xyz": np.array([15.0, 0.0, 0.0])}]}

        clusters = _cluster_covalent_organic_instances([nag1, nag2, distant_lig])
        cluster_sets = [set(c) for c in clusters]
        self.assertEqual(len(cluster_sets), 2)
        self.assertIn({0, 1}, cluster_sets)
        self.assertIn({2}, cluster_sets)


class TestDistillerUtilities(unittest.TestCase):
    """Tests for Kabsch RMSD, heterogen classification, ID allocation, and CLI parsing."""

    def test_kabsch_rmsd_exact_under_rigid_body_transform(self):
        rng = np.random.default_rng(42)
        pts = rng.normal(size=(25, 3)) * 5.0
        # Proper SO(3) rotation via QR decomposition
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0:
            q_mat[:, 0] *= -1.0
        translation = np.array([12.5, -7.3, 4.1])
        transformed = pts @ q_mat.T + translation

        unaligned, aligned = kabsch_rmsd(pts, transformed)
        self.assertIsNotNone(unaligned)
        self.assertIsNotNone(aligned)
        self.assertGreater(unaligned, 1.0)
        self.assertAlmostEqual(aligned, 0.0, places=10)

    def test_kabsch_rmsd_enforces_proper_rotation_on_reflection(self):
        # Asymmetric chiral tetrahedron vs its mirror image must have aligned RMSD > 0
        tetra = np.array([
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.5],
        ])
        mirror = tetra.copy()
        mirror[:, 2] *= -1.0
        _, aligned = kabsch_rmsd(tetra, mirror)
        self.assertGreater(aligned, 0.5)

    def test_kabsch_rmsd_single_atom_and_empty_inputs(self):
        u1, a1 = kabsch_rmsd([[0.0, 0.0, 0.0]], [[3.0, 4.0, 0.0]])
        self.assertAlmostEqual(u1, 5.0, places=10)
        self.assertAlmostEqual(a1, 0.0, places=10)
        self.assertEqual(kabsch_rmsd([], []), (None, None))

    def test_heterogen_classification(self):
        self.assertEqual(classify_heterogen_category("ZN", 1), "metal_ion")
        self.assertEqual(classify_heterogen_category("FE", 1), "metal_ion")
        self.assertEqual(classify_heterogen_category("HEM", 43), "organic_ligand")
        self.assertEqual(classify_heterogen_category("NAG", 14), "glycan")
        self.assertEqual(classify_heterogen_category("SEP", 10), "ptm")
        self.assertEqual(classify_heterogen_category("DA", 21), "nucleic")
        self.assertEqual(classify_heterogen_category("ATP", 31), "organic_ligand")

    def test_chain_and_ligand_id_allocation_collision_safety(self):
        cid = pick_unused_chain_id({"A", "B", "L"}, preferred="L")
        self.assertNotIn(cid, {"A", "B", "L"})
        self.assertEqual(len(cid), 1)

        used = {"L01", "LIG"}
        c1, nxt = _allocate_unique_ligand_comp_id(used, 1)
        self.assertEqual(c1, "L02")
        self.assertEqual(nxt, 3)

        # Overflow past 99 -> valid 3-character base-36 ID
        c_over, _ = _allocate_unique_ligand_comp_id(set(), 100)
        self.assertEqual(len(c_over), 3)
        self.assertTrue(c_over.startswith("X"))

    def test_cli_arg_parsing_defaults_and_flags(self):
        args = parse_args(["complex.cif", "--ligand-mode", "frozen", "--no-xray-h-adjust"])
        self.assertEqual(args.input, "complex.cif")
        self.assertEqual(args.ligand_mode, "frozen")
        self.assertTrue(args.no_xray_h_adjust)
        self.assertEqual(args.max_iter, 450)
        self.assertEqual(args.planarity_k, 300000.0)


if __name__ == "__main__":
    unittest.main()
