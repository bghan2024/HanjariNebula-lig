# HanjariNebula-lig (HanjariNebula Engine OS Suite)

[![Version](https://img.shields.io/badge/Engine-v3.2.1%20%7C%20Distiller%20v8.1.1-blue.svg)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![OpenMM](https://img.shields.io/badge/Backend-OpenMM%208%20%7C%20AMBER%20ff14SB-green.svg)](https://openmm.org/)
[![License](https://img.shields.io/badge/License-Academic%20Free%20%2F%20Commercial%20Contract-orange.svg)](LICENSE)

> **A 100% Phenix-free, CCP4-free, map-free hybrid physical refinement & explicit hydration suite for proteins, multi-ligands, covalent inhibitors, branched glycans, organometallic cofactors, PTMs, and metalloproteins.**

**HanjariNebula-lig** combines two tightly integrated modules:
- **[`HanjariNebulaEngine_OS_v3.py`](HanjariNebulaEngine_OS_v3.py)** (`v3.2.1`) — The OpenMM 8 hybrid physical refinement engine with force-field-agnostic 3D covalent topology perception, scale-invariant planarity restraints, inter-residue covalent clustering, protein-organic covalent link perception, and X-ray electron-cloud hydrogen rescaling.
- **[`HanjariFold2_CosmicDistiller_OS_v8.py`](HanjariFold2_CosmicDistiller_OS_v8.py)** (`v8.1.1`) — The end-to-end Gemmi-native parser, explicit TIP3P hydration shell builder, refinement orchestrator, steric water pruner, PRODIGY-LIG dry exporter, and Kabsch RMSD / contact quality auditor.

Designed specifically to bridge AI structure prediction outputs (AlphaFold 3, Boltz, Chai-1, RoseTTAFold All-Atom, DiffDock) and experimental crystal/cryo-EM complexes directly into clash-free, physically refined, MolProbity- and PRODIGY-LIG-ready structures—without external ligand parameterization tools (no `Antechamber`, `eLBOW`, `AceDRG`, or `OpenFF` required).

---

## Key Capabilities

| Feature | Description |
| :--- | :--- |
| **Zero External Ligand Parameterizers** | Infers covalent bonds, valence angles, planar aromatic rings, acyclic $sp^2$ trigonal centers, 1-2/1-3 exclusions, 1-4 scaling, and net-neutral partial charges directly from 3D coordinates using Cordero covalent radii and Pauling electronegativity increments. |
| **Inter-Instance Covalent Clustering** | Automatically groups covalently linked heterogens (e.g., `NAG-NAG-BMA-MAN` N-glycan trees, dinucleotides, multi-residue peptidomimetics) via Union-Find so glycosidic and inter-residue bonds never experience nonbonded steric explosions. |
| **Protein–Organic Covalent Link Perception** | Automatically detects covalent bonds between protein heavy atoms and organic atoms (e.g., `CYS:SG`–warhead, `ASN:ND2`–`NAG:C1`, backbone–PTM links) and injects harmonic bonds plus 1-2/1-3 exclusions (including attached protein hydrogens). |
| **Organometallic & Zinc-Finger Protection** | Supports transition-metal coordination radii/valences (Heme `Fe–N`, Chlorophyll `Mg–N`, `Fe–S` clusters) and automatically assigns AMBER deprotonated `CYM` to thiophilic metal-bound or covalent-warhead cysteines while protecting disulfide `CYX` bridges. |
| **3D Cage & Aliphatic Safety** | SVD-based planarity detection (`max_oop < 0.18 Å` for 5/6-membered rings; angle sum `> 351°` for acyclic $sp^2$) preserves aromatic/amide planarity with ~0.02 Å ESD without flattening saturated rings or strained 3D cages (cubane, adamantane, bicyclic scaffolds). |
| **Internal PTM Chain-Break Isolation** | Cleanly splits polypeptide chains at mid-chain PTMs (`SEP`, `TPO`, `PTR`, `CSO`, etc.) during minimization so OpenMM never creates spurious ~5 Å peptide bonds, then seamlessly re-merges chains and removes internal `OXT` artifacts. |
| **Organic/Metal-Protected Hydration & Scaling** | Builds an explicit TIP3P hydration shell (2.8–3.8 Å) with separate clearance zones for organics (3.2 Å) and metals (2.4 Å), slab-chunked memory protection for giant complexes, multi-chain water partitioning (`<= 9,000` HOH/chain), and post-minimization water pruning (2.6 Å organic vs. 1.9 Å metal to preserve coordinating waters). |
| **MolProbity & PRODIGY-LIG Ready** | Optional X-ray electron-cloud X–H rescaling (Reduce/Phenix standards), preserved B-factors/pLDDT scores, clean single-character chain IDs, and automatic water-free `distilled_final_dry.pdb` generation. |

---

## Pipeline Architecture

```mermaid
flowchart TD
    A["Input Structure (.pdb / .cif / .mmcif)"] --> B["Gemmi Universal Parser<br/>Chain Sanitization & Altloc Removal"]
    B --> C["Standard Protein Segments<br/>(Mid-Chain PTM Break Isolation)"]
    B --> D["Heterogen Extraction & H-Stripping<br/>(Ligands, Glycans, PTMs, Nucleics, Metals)"]
    C --> E["PDBFixer Heavy-Atom Repair<br/>(Built-in MSE -> MET Fallback)"]
    E --> F["Protected TIP3P Hydration Shell<br/>(Organic 3.2 Å / Metal 2.4 Å Clearance)"]
    D --> G["Covalent Clustering & 3D Graph Perception<br/>(Bonds, Angles, SVD Planarity, Prot-Org Links)"]
    F --> H["HanjariNebulaEngine_OS (OpenMM 8)<br/>Stage 1: H & Solvent Relax (40x Lock)<br/>Stage 2: Full L-BFGS Co-Refinement"]
    G --> H
    H --> I["Reassembly & Steric Water Pruning<br/>(2.6 Å Organic / 1.9 Å Metal Cutoffs)"]
    I --> J["Outputs:<br/>distilled_final.pdb<br/>distilled_final_dry.pdb (PRODIGY-Ready)<br/>distilled_final.cif (optional)"]
    I --> K["Gemmi + Kabsch Quality & Steric Audit"]
```

---

## Physical & Mathematical Formulation

The hybrid potential energy function minimized via two-stage L-BFGS optimization (Liu & Nocedal, 1989) in OpenMM 8 (Eastman et al., 2024) is:

$$
E_{\text{total}} = E_{\text{ff14SB/TIP3P}} + E_{\text{pos}} + E_{\text{org,bond}} + E_{\text{org,angle}} + E_{\text{org,planar}} + E_{\text{org/met,NB}}
$$

| Energy Term | Mathematical Form | Default Stiffness / Parameters | Physical Role |
| :--- | :--- | :--- | :--- |
| **Protein & Solvent** | AMBER ff14SB + TIP3P (1.2 nm non-periodic cutoff) | Standard ff14SB/TIP3P | Full protein stereochemistry, rotamers, H-bonds, hydration |
| **Positional Restraints** | $E_{\text{pos}} = \sum_i k_{\text{scale}}\,k_{0,i}\,\|\mathbf{r}_i - \mathbf{r}_{0,i}\|^2$ | Backbone `300`, Pocket `180`, Sidechain `60`, Ligand `120`, Metal `800` $\text{kJ mol}^{-1}\text{nm}^{-2}$ | Hierarchical drift control (`k_scale = 40` in Stage 1, `1.0` in Stage 2) |
| **Organic Covalent Bonds** | $\frac{1}{2}k_b(r_{ij} - r_{0,ij})^2$ | $k_b = 250{,}000\;\text{kJ mol}^{-1}\text{nm}^{-2}$ (~0.02 Å ESD) | Preserves inferred ligand/glycan/cofactor & protein–ligand bonds |
| **Organic Valence Angles** | $\frac{1}{2}k_\theta(\theta_{ucw} - \theta_{0,ucw})^2$ | $k_\theta = 1{,}500\;\text{kJ mol}^{-1}\text{rad}^{-2}$ (~2.3° ESD) | Maintains local hybridization ($sp^3$/$sp^2$/coordination) |
| **Scale-Invariant Planarity** | $\frac{1}{2}k_{\text{oop}} \dfrac{((\mathbf{r}_1 - \mathbf{r}_2)\cdot\mathbf{n})^2}{\|\mathbf{n}\|^2 + 10^{-12}}$ | $k_{\text{oop}} = 300{,}000\;\text{kJ mol}^{-1}\text{nm}^{-2}$ (~0.02–0.03 Å ESD) | Enforces flatness on aromatic rings & acyclic $sp^2$ centers |
| **Nonbonded (Org/Metal)** | LJ 12-6 + Coulomb (1-2/1-3 excluded, 0.5x 1-4) | GAFF/UFF/Li-Merz LJ; $\Delta q_{ij} = \text{clip}(0.22(\chi_j - \chi_i), \pm 0.35)$ | Steric clash removal, electrostatics, metal coordination |

---

## Installation

### Recommended: Conda / Mamba (`conda-forge`)

OpenMM and PDBFixer ship native GPU/CPU binaries on `conda-forge`:

```bash
# Clone the repository
git clone https://github.com/bghan2024/HanjariNebula-lig.git
cd HanjariNebula-lig

# Create and activate the reproducible environment
conda env create -f environment.yml
conda activate hanjarinebula
```

Or install manually into an existing Conda environment:

```bash
conda install -c conda-forge python>=3.9 openmm>=8.0 pdbfixer numpy scipy gemmi
```

> **Note on GPU acceleration:** OpenMM automatically selects `CUDA -> OpenCL -> CPU` (`--platform auto`). For headless CPU-only servers, `--platform CPU` can be passed explicitly. `pdbfixer` is optional—if omitted or bypassed via `--skip-pdbfixer`, CosmicDistiller automatically applies its built-in `MSE -> MET` fallback guard.

---

## Quick Start

### 1. Command-Line Usage (`HanjariFold2_CosmicDistiller_OS_v8.py`)

**Standard flexible protein–ligand / multi-ligand / glycan / metal co-refinement:**
```bash
python HanjariFold2_CosmicDistiller_OS_v8.py complex.cif -o refined_out
```

**Rigid-ligand (`frozen`) pocket refinement (strictly zero ligand movement):**
```bash
python HanjariFold2_CosmicDistiller_OS_v8.py docked_pose.pdb -o refined_frozen --ligand-mode frozen
```

**Export hydrated PDB, water-free PRODIGY-LIG PDB, and mmCIF on GPU:**
```bash
python HanjariFold2_CosmicDistiller_OS_v8.py af3_prediction.cif -o af3_refined --export-cif --platform CUDA
```

**Retain AMBER nuclear X–H bond lengths (for downstream MD simulations instead of X-ray/MolProbity):**
```bash
python HanjariFold2_CosmicDistiller_OS_v8.py complex.pdb -o md_ready --no-xray-h-adjust
```

### 2. Python API Usage

```python
from HanjariFold2_CosmicDistiller_OS_v8 import HanjariFold2CosmicDistiller_OS_v8

runner = HanjariFold2CosmicDistiller_OS_v8(
    input_path="complex.cif",
    output_dir="refined_out",
    ligand_mode="flexible",
    max_iterations=450,
    export_dry=True,
    export_cif=True,
)
final_pdb = runner.run()
```

Or invoke the low-level OpenMM engine directly:

```python
from HanjariNebulaEngine_OS_v3 import HanjariNebulaEngine_OS

engine = HanjariNebulaEngine_OS(
    max_iterations=450,
    ligand_mode="flexible",
    planarity_k=300000.0,
    platform_name="auto",
)
engine.minimize_structure("protein_hydrated.pdb", "refined.cif")
```

---

## CLI Reference

| Argument | Default | Description |
| :--- | :--- | :--- |
| `input` | *(required)* | Input structure file (`.pdb`, `.cif`, or `.mmcif`). |
| `-o, --output-dir` | `HF2_UNIVERSAL_OS_<ts>` | Output directory path. |
| `-V, --version` | — | Show CosmicDistiller and NebulaEngine version numbers. |
| `--ligand-mode` | `flexible` | `flexible` (3D covalent graph co-refinement) or `frozen` (rigid steric volume). |
| `--max-iter` | `450` | Stage 2 L-BFGS maximum iterations. |
| `--stage1-iter` | `150` | Stage 1 heavy-atom-locked H/water pre-relaxation iterations. |
| `--tolerance` | `15.0` | L-BFGS convergence tolerance (`kJ/mol/nm`). |
| `--backbone-k` | `300.0` | Backbone heavy-atom restraint `k0` (`kJ/mol/nm^2`). |
| `--pocket-k` | `180.0` | Pocket sidechain restraint `k0` (`kJ/mol/nm^2`). |
| `--restraint-k` | `60.0` | Bulk sidechain restraint `k0` (`kJ/mol/nm^2`). |
| `--ligand-k` | `120.0` | Flexible organic heavy-atom restraint `k0` (`kJ/mol/nm^2`). |
| `--metal-k` | `800.0` | Metal/ion positional restraint `k0` (`kJ/mol/nm^2`). |
| `--planarity-k` | `300000.0` | Scale-invariant out-of-plane planarity constant (`kJ/mol/nm^2`). |
| `--pocket-radius` | `4.5` | Pocket shielding radius around organics/metals (Å). |
| `--water-spacing` | `4.5` | Explicit TIP3P hydration grid spacing (Å). |
| `--pre-water-clearance` | `3.2` | Pre-minimization water–organic exclusion radius (Å). |
| `--pre-metal-clearance` | `2.4` | Pre-minimization water–metal exclusion radius (Å). |
| `--water-o-cutoff` | `2.6` | Post-minimization water O–organic clash cutoff (Å). |
| `--water-h-cutoff` | `2.0` | Post-minimization water H–organic clash cutoff (Å). |
| `--metal-water-o-cutoff` | `1.9` | Post-minimization water O–metal clash cutoff (Å). |
| `--metal-water-h-cutoff` | `1.5` | Post-minimization water H–metal clash cutoff (Å). |
| `--ligand-chain` | `auto` | Preferred 1-character chain ID for the first standalone ligand. |
| `--no-rename-duplicates` | `False` | Keep duplicate organic ligand residue names instead of `L01, L02, ...`. |
| `--platform` | `auto` | OpenMM compute platform (`auto`, `CUDA`, `OpenCL`, `CPU`). |
| `--no-dry` | `False` | Skip exporting water-free `distilled_final_dry.pdb`. |
| `--export-cif` | `False` | Export additional mmCIF (`distilled_final.cif`). |
| `--skip-pdbfixer` | `False` | Bypass PDBFixer (uses built-in `MSE -> MET` fallback guard). |
| `--no-xray-h-adjust` | `False` | Retain AMBER nuclear X–H bond lengths instead of X-ray electron-cloud lengths. |
| `--keep-temp` | `False` | Retain intermediate temporary files for debugging. |

---

## Output Files

Inside `--output-dir`:
1. **`distilled_final.pdb`** — Fully refined, explicitly hydrated complex with clean chain IDs, preserved B-factors/pLDDT, and steric-guarded solvent.
2. **`distilled_final_dry.pdb`** — Water-free complex ready for binding affinity prediction (e.g., **PRODIGY-LIG**), docking rescoring, or downstream analysis.
3. **`distilled_final.cif`** *(when `--export-cif` is set)* — Modern mmCIF output compatible with Mol*, ChimeraX, and PDB deposition pipelines.

---

## Running Unit Tests

Core topology perception, covalent clustering, Kabsch RMSD, and heterogen classification tests can be executed directly with Python's built-in `unittest` (requires only `numpy` and `scipy`):

```bash
python -m unittest discover -s tests -v
```

---

## Scientific References

1. **OpenMM 8:** Eastman, P., Galvelis, R., Peláez, R. P., et al. (2024). OpenMM 8: Molecular Dynamics Simulation with Machine Learning Potentials. *J. Phys. Chem. B*, 128(1), 109–116. https://doi.org/10.1021/acs.jpcb.3c06662
2. **AMBER ff14SB:** Maier, J. A., Martinez, C., Kasavajhala, K., Wickstrom, L., Hauser, K. E., & Simmerling, C. (2015). ff14SB: Improving the Accuracy of Protein Side Chain and Backbone Parameters from ff99SB. *J. Chem. Theory Comput.*, 11(8), 3696–3713. https://doi.org/10.1021/acs.jctc.5b00255
3. **TIP3P Water Model:** Jorgensen, W. L., Chandrasekhar, J., Madura, J. D., Impey, R. W., & Klein, M. L. (1983). Comparison of simple potential functions for simulating liquid water. *J. Chem. Phys.*, 79(2), 926–935. https://doi.org/10.1063/1.445869
4. **Covalent Radii:** Cordero, B., Gómez, V., Platero-Prats, A. E., et al. (2008). Covalent radii revisited. *Dalton Trans.*, (21), 2832–2838. https://doi.org/10.1039/b801115j
5. **GAFF:** Wang, J., Wolf, R. M., Caldwell, J. W., Kollman, P. A., & Case, D. A. (2004). Development and testing of a general Amber force field. *J. Comput. Chem.*, 25(9), 1157–1174. https://doi.org/10.1002/jcc.20035
6. **UFF:** Rappé, A. K., Casewit, C. J., Colwell, K. S., Goddard, W. A., III, & Skiff, W. M. (1992). UFF, a full periodic table force field for molecular mechanics and molecular dynamics simulations. *J. Am. Chem. Soc.*, 114(25), 10024–10035. https://doi.org/10.1021/ja00051a040
7. **Divalent Metal LJ Parameters:** Li, P., Roberts, B. P., Chakravorty, D. K., & Merz, K. M., Jr. (2013). Rational Design of Particle Mesh Ewald Compatible Lennard-Jones Parameters for +2 Metal Cations in Explicit Solvent. *J. Chem. Theory Comput.*, 9(6), 2733–2748. https://doi.org/10.1021/ct400146w
8. **Monovalent Ion LJ Parameters:** Li, P., Song, L. F., & Merz, K. M., Jr. (2015). Systematic Parameterization of Monovalent Ions Employing the Nonbonded Model. *J. Chem. Theory Comput.*, 11(4), 1645–1657. https://doi.org/10.1021/ct500918t
9. **Electronegativity Partial Charges:** Gasteiger, J., & Marsili, M. (1980). Iterative partial equalization of orbital electronegativity—a rapid access to atomic charges. *Tetrahedron*, 36(22), 3219–3228. https://doi.org/10.1016/0040-4020(80)80168-2
10. **Crystallographic Restraint Targets:** Engh, R. A., & Huber, R. (1991). Accurate bond and angle parameters for X-ray protein structure refinement. *Acta Crystallogr. A*, 47(4), 392–400. https://doi.org/10.1107/S0108767391001071
11. **L-BFGS Optimization:** Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Math. Program.*, 45(1–3), 503–528. https://doi.org/10.1007/BF01589116
12. **GEMMI Library:** Wojdyr, M. (2022). GEMMI: A library for structural biology. *Journal of Open Source Software*, 7(73), 4200. https://doi.org/10.21105/joss.04200
13. **Kabsch Superposition:** Kabsch, W. (1976). *Acta Crystallogr. A*, 32(5), 922–923 (https://doi.org/10.1107/S0567739476001873); Kabsch, W. (1978). *Acta Crystallogr. A*, 34(5), 827–828 (https://doi.org/10.1107/S0567739478001680).
14. **All-Atom Contacts & X–H Lengths:** Word, J. M., et al. (1999). *J. Mol. Biol.*, 285(4), 1711–1733 (https://doi.org/10.1006/jmbi.1998.2400); Allen, F. H., & Bruno, I. J. (2010). *Acta Crystallogr. B*, 66(3), 380–386 (https://doi.org/10.1107/S0108768110012048); Williams, C. J., et al. (2018). *Protein Sci.*, 27(1), 293–315 (https://doi.org/10.1002/pro.3330).
15. **PRODIGY-LIG:** Vangone, A., Schaarschmidt, J., Koukos, P., et al. (2019). Large-scale prediction of binding affinity in protein-small ligand complexes: the PRODIGY-LIG web server. *Bioinformatics*, 35(9), 1585–1587. https://doi.org/10.1093/bioinformatics/bty816

---

## Citation

If you use **HanjariNebula-lig** (`HanjariNebulaEngine_OS` / `HanjariFold2_CosmicDistiller_OS`) in academic research, please cite:

```bibtex
@software{han2026hanjarinebula,
  author       = {Han, Byeong-gu},
  title        = {HanjariNebula Engine OS Suite: Universal Organic, Multi-Ligand, Glycan, and Metal Physical Refinement Engine},
  year         = {2026},
  version      = {3.2.1 / 8.1.1},
  url          = {https://github.com/bghan2024/HanjariNebula-lig}
}
```

You can also use GitHub's **"Cite this repository"** button powered by [`CITATION.cff`](CITATION.cff).

---

## License

Copyright (c) 2026 **Han Byeong-gu** (`hanbyeonggu@gmail.com`). All rights reserved.

- **Academic & Non-Commercial Research Use:** Free of charge with attribution and citation.
- **Commercial & For-Profit Use:** Strictly requires a separate written commercial license agreement.

See [`LICENSE`](LICENSE) for full legal terms, or contact **hanbyeonggu@gmail.com** for commercial licensing inquiries.
