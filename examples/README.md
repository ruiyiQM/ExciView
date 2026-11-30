# Examples

Each independently authored synthetic example runs offline and includes expected outputs.

- [`mulliken/`](mulliken/) shows retained-weight atomic and orbital populations in MgO.
- [`average_density/`](average_density/) shows incoherent average hole and electron cubes in MgO.
- [`conditional_density/`](conditional_density/) shows electron localization near a fixed hole in rock-salt LiF.

The tiny machine-only format fixture lives under
[`tests/fixtures/synthetic_periodic/`](../tests/fixtures/synthetic_periodic/).
Generated historical MgO/Water artifacts are intentionally not restored because
they lack a complete same-run provenance and redistribution contract.
