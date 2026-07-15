# Thermally Activated Long-Range Entanglement

This directory contains the code and numerical data used to generate Figs. 1 and 2 of the accompanying manuscript, *Thermally Activated Long-Range Entanglement from Non-Abelian Conservation Laws*.

## Contents

- `Thermally_Activated_Entanglement_Figure_Reproduction.ipynb`: recommended panel-by-panel reproduction notebook. A normal **Run All** uses the distributed exact-diagonalization data and is fast.
- `make_prl_figures.py`: command-line script that regenerates the six figure panels as separate PDF files.
- `nonintegrable_su2_ed.py`: full singlet-sector exact diagonalization for the open spin-1/2 J1-J2 chain with `J2/J1 = 0.37`.
- `data/nonintegrable_ed_data.csv`: sector-averaged representation yields and Casimir moments.
- `data/nonintegrable_pj_data.csv`: half-chain spin probability distributions.

## Requirements

Python 3.10 or later with NumPy, SciPy, and Matplotlib is recommended. Jupyter is needed only for the notebook.

```bash
python -m pip install numpy scipy matplotlib jupyter
```

## Reproduce the figures

For a quick command-line reproduction using the distributed numerical data:

```bash
python make_prl_figures.py
```

The six PDF panels are written to `generated_figures/`. Alternatively, open the notebook and select **Run All**; it writes PDF and PNG panels to `figure_notebook_outputs/`.

To regenerate the numerical data directly from the Hamiltonian, run:

```bash
python nonintegrable_su2_ed.py
python make_prl_figures.py
```

The full exact-diagonalization run overwrites both CSV files. Calculations through `N = 14` use the dense `S^z = 0` basis, while `N = 16` uses a noncrossing valence-bond singlet basis. The full run is therefore substantially more computationally demanding than figure generation from the distributed data.

## Citation

If this code is useful in your work, please cite:

> Shuai Zeng, “Thermally Activated Long-Range Entanglement from Non-Abelian Conservation Laws,” arXiv:2607.12710 [quant-ph] (2026).

Preprint: https://arxiv.org/abs/2607.12710
