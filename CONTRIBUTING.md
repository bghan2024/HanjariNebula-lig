# Contributing to HanjariNebula-lig

Thank you for your interest in contributing to the **HanjariNebula Engine OS Suite**!

## Reporting Bugs & Edge Cases

When opening an issue on GitHub, please include:
1. **Engine & Distiller versions** (`python HanjariFold2_CosmicDistiller_OS_v8.py --version`).
2. **Environment details** (OS, Python version, OpenMM version & platform `CUDA`/`OpenCL`/`CPU`, Gemmi version).
3. **Minimal reproducible input** (e.g., PDB ID or anonymized minimal `.pdb`/`.cif` snippet) and the exact CLI command.
4. **Full console output** including the Gemmi Quality & Steric Audit block or traceback.

## Pull Requests

1. Fork the repository and create a feature branch (`git checkout -b fix/your-topic`).
2. Follow PEP 8 formatting (`ruff check .`, line length <= 100 where practical) and preserve NumPy-style docstrings and type annotations.
3. Add or update unit tests in `tests/` and verify that all tests pass:
   ```bash
   python -m unittest discover -s tests -v
   ```
4. Keep backward compatibility with existing CLI flags and `HanjariNebulaEngine_OS` method signatures unless explicitly discussed in an issue.

## Licensing Agreement for Contributions

By submitting a pull request or patch to this repository, you agree that your contribution may be distributed under the repository's dual-use license terms described in [`LICENSE`](LICENSE).
