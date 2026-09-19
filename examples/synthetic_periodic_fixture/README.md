# Synthetic periodic contract fixture

This tiny fixture is independently authored for ExciView and may be redistributed under the repository `LICENSE`. It exercises the complete supported file contract:

- a `2×1×1`, `1v×1c`, two-state complex ELSI CSC file;
- transition-dipole parsing;
- one retained-mass cube request per carrier;
- one retained-mass Mulliken request;
- versioned, hash-pinned average-density and Mulliken validation.

It is **not FHI-aims output and not a physical benchmark**. The private Si Euler artifact remains the real format/scientific-pipeline golden run because the FHI-aims academic agreement does not expressly grant redistribution rights for generated output.

Validate the fixture from the repository root:

```sh
exciview-validate examples/synthetic_periodic_fixture \
  examples/synthetic_periodic_fixture/manifest.json --json

exciview-report examples/synthetic_periodic_fixture 0 /tmp/exciview-state-0 \
  --retained-mass 1
```
