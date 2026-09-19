# Legacy MgO mapping/grid audit

The former MgO example was **not** a complete or reproducible ExciView run. It
lacked same-run `control.in`, `geometry.in`, completed `aims.out`, and BSE
coefficients, and its cube request set was incomplete. Consequently it could
only audit a subset of file naming and cube-grid consistency; it could not
validate exciton weights, reconstruct average densities, or serve as a physical
benchmark.

The generated FHI-aims outputs and the notebook that depended on them were
removed from the release tree because:

- incomplete data can produce a misleading apparent workflow;
- large generated scientific artifacts do not belong in Git;
- FHI-aims outputs are not relicensed under ExciView's BSD-3-Clause license;
- redistribution permission for a real FHI-aims fixture has not been established.

Use [`../synthetic_periodic_fixture/`](../synthetic_periodic_fixture/) for the
public end-to-end contract test. A real MgO run may be used privately only after
all artifacts satisfy `docs/data-contract.md`; do not infer missing metadata or
normalization.
