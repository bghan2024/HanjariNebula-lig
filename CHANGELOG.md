# Changelog

All notable changes to the **HanjariNebula Engine OS Suite** (`HanjariNebulaEngine_OS` and
`HanjariFold2_CosmicDistiller_OS`) are documented in this file.

---

## [3.2.1 / 8.1.1] — 2026-12-09 (GitHub Public Release Hardening)

### `HanjariNebulaEngine_OS` v3.2.1
- **Fixed** potential duplicate-particle crash in `CustomCompoundBondForce` for degree-2 planar
  ring atoms adjacent to fused 3-membered rings (`x != c and x != n2`).
- **Fixed** redundant planar-cycle entries by deduplicating detected rings with `frozenset`.
- **Fixed** defensive nonbonded exception handling (`nb_force.addException(..., replace=True)`).
- **Added** complete element coverage in `COV_RADII_ANG`, `MAX_VALENCE`, `PAULING_EN`, and
  `ELEMENT_LJ_PARAMS` (adding `H`, `D`, `LI`, `RB`, `SR`, `CS`, `BA`, `PB`, etc. from Cordero
  et al. 2008 and Pauling–Allred scales).
- **Added** `adjust_hydrogens_for_xray` parameter (default `True`) so MD/neutron users can
  optionally retain AMBER nuclear X–H bond lengths.
- **Added** strict input parameter validation, O(1) altloc atom lookup, explicit UTF-8 file I/O,
  stricter mmCIF `_atom_site` line matching, and deferred OpenMM import error handling.
- **Documentation** added full Hamiltonian formulations, NumPy-style docstrings, dual-license
  headers, and 14 verified peer-reviewed scientific citations with DOIs.

### `HanjariFold2_CosmicDistiller_OS` v8.1.1
- **Fixed** AMBER `ff14SB` crash on selenomethionine (`MSE`) structures when `--skip-pdbfixer`
  is set or `pdbfixer` is not installed by adding a built-in `MSE -> MET` (`SE -> SD`) guard.
- **Fixed** duplicate organic ligand auto-renaming collision when the input structure already
  contains a ligand named `L01` (and added base-36 support for >99 ligands in 3-char PDB format).
- **Fixed** memory blowup risk on giant macromolecular complexes in `build_hydration_shell` by
  automatically switching to slab-chunked voxel screening above 2M grid points.
- **Fixed** residual empty water chains left behind after post-minimization steric water pruning.
- **Fixed** `kabsch_rmsd` reflection-determinant check (`-1.0 if det < 0.0 else 1.0`) to prevent
  degenerate `np.sign(0.0) == 0.0` behavior.
- **Added** `--version` and `--no-xray-h-adjust` CLI flags, multi-model input notice, explicit
  UTF-8 file I/O, CLI parameter validation, and `main()` entry point for packaging.

---

## [3.2.0 / 8.1.0] — Universal Organic, Glycan, Covalent & Metal Edition

### `HanjariNebulaEngine_OS` v3.2.0
- Inter-instance covalent clustering for multi-residue glycan trees (`NAG-NAG-BMA-MAN`) and
  polymeric heterogens.
- Protein–organic covalent link perception (covalent Cys warheads, N/O-glycans, PTMs) with
  harmonic bonds and 1-2/1-3 exclusions.
- Organometallic cofactor support (`Fe–N` heme, `Mg–N` chlorophyll, `Fe–S` clusters) and
  automatic `CYM` deprotonation guard for metal- and covalent-ligand-bound cysteines.
- Altloc restraint guard, element-aware bond bounds, and format-safe PDB/mmCIF output.

### `HanjariFold2_CosmicDistiller_OS` v8.1.0
- Orphan hydrogen stripping on extracted heterogens.
- Smart multi-ligand, glycan, PTM, cofactor, and nucleic acid classification with grouped chains.
- Internal PTM chain-break isolation during minimization and seamless post-refinement re-merging.
- Multi-chain hydration scaling (`<= 9,000` HOH/chain) and independent post-minimization water
  cutoffs for organics (2.6 Å) vs. metals (1.9 Å).
- Multi-character mmCIF chain ID sanitization and `--planarity-k` forwarding.
