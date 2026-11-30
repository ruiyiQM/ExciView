# Examples

These are human-facing, independently authored **synthetic MgO** examples:

- [`mulliken/`](mulliken/) — retained-weight atomic and orbital populations.
- [`average_density/`](average_density/) — weighted average hole/electron cubes with visible spatial structure.

Both examples are runnable and include expected outputs. They exercise ExciView's
workflow and validation contracts, but they are **not FHI-aims output and not
physical MgO benchmarks**.

The tiny machine-only format fixture lives under
[`tests/fixtures/synthetic_periodic/`](../tests/fixtures/synthetic_periodic/).
Generated historical MgO/Water artifacts are intentionally not restored because
they lack a complete same-run provenance and redistribution contract.
