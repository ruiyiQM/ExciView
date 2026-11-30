# Synthetic LiF conditional electron density

This offline example uses a rock-salt LiF primitive cell, a 2 × 2 × 1
k mesh, and an 8³ primitive grid. A synthetic F 2pₓ-like valence
orbital and Li-centered 2s-like conduction orbital illustrate a localized
Frenkel-type excitation. The hole is fixed 0.28 Å from fluorine along +x
to sample a valence lobe. The electron density peaks at the neighboring Li
site. The full BvK density has an RMS hole–electron distance of about 1.74 Å
and an inverse participation volume of about 2.35 Å³.

```sh
python examples/conditional_density/run.py /tmp/exciview-lif
exciview-conditional validate examples/conditional_density/input --json
```

The runner writes `conditional-density.json`, `conditional-density.npz`, and
`conditional-density.cube`. The JSON and NPZ describe the full normalized BvK
probability density in Å⁻³. The cube shows one primitive cell around the hole
in bohr⁻³. Open it in VESTA, VMD, or ChimeraX and start with an isovalue of
0.015 bohr⁻³. The cube retains the full density's scale within the crop.

`build_input.py` reconstructs the independently authored Gaussian Bloch sums,
LibBSE text files, and validation inputs. These synthetic inputs and expected
results are licensed under the [BSD 3-Clause License](../../LICENSE). This is
the offline Stage 2 baseline. Stage 4.5 will refresh the LiF showcase with
real ETH Euler data from FHI-aims `libBSE_develop` → LibBSE → ExciView.
