"""Interactive command-line entry point for ExciView."""

import argparse

from exciview import __version__
from exciview.analysis import mulliken, reciprocal, volumetric
from exciview.data import ExcitonState
from exciview.run import RunMetadata


def main(argv=None):
    """Collect calculation metadata, load an exciton, and run the selected analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", nargs="?", help="Completed FHI-aims run")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    print("==================================================")
    print("          ExciView: BSE Analysis Toolkit          ")
    print("==================================================")

    run_dir = args.run_directory or input("FHI-aims run directory [.]: ").strip() or "."
    try:
        metadata = RunMetadata.from_directory(run_dir)
    except (FileNotFoundError, ValueError) as error:
        return print(f"[Error] {error}")

    print(
        f"Detected {metadata.k_grid} grid, {metadata.nv} valence × "
        f"{metadata.nc} conduction bands, {metadata.bse_channel} TDA."
    )
    try:
        s_idx = int(input(f"State Index [0-{metadata.dimension - 1}]: "))
    except ValueError:
        return print("[Error] State index must be an integer.")
    if not 0 <= s_idx < metadata.dimension:
        return print(f"[Error] State index must be in [0, {metadata.dimension - 1}].")

    # Load the selected state once; all menu actions reuse this in-memory object.
    try:
        exciton = ExcitonState.from_run(metadata, s_idx)
    except (OSError, ValueError) as error:
        return print(f"[Error] {error}")

    while True:
        print("\n--- Menu ---")
        print("1. [Mulliken] Generate Inputs")
        print("2. [Mulliken] Analyze Output")
        print("3. [Volumetric] Generate Inputs (Avg)")
        print("4. [Volumetric] Sum Cubes (Avg)")
        print("5. [Reciprocal] Band/BZ Analysis")
        print("0. Exit")
        
        opt = input("Select: ").strip()
        
        if opt == "0":
            break
        try:
            if opt == "1":
                retained = float(input("Retained probability mass %: ")) / 100
                mulliken.generate_mulliken_inputs(exciton, retained)
            elif opt == "2":
                pat = input("Pattern: ")
                off = int(input("Offset: "))
                mulliken.analyze_mulliken_output(
                    exciton, pat, off, "mulliken_snippet.in",
                    bundle_prefix=f"mulliken_state_{exciton.id}",
                )
            elif opt == "3":
                retained = float(input("Retained probability mass %: ")) / 100
                volumetric.generate_cube_inputs(exciton, retained)
            elif opt == "4":
                pat = input("Pattern: ")
                unit = input("Cube density unit [bohr^-3/angstrom^-3]: ").strip()
                volumetric.sum_average_density(
                    exciton,
                    pat,
                    bundle_prefix=f"average_density_state_{exciton.id}",
                    density_unit=unit,
                )
            elif opt == "5":
                reciprocal.analyze_bz_and_bands(exciton)
            else:
                print("[Error] Unknown menu option.")
        except (FileNotFoundError, OSError, TypeError, ValueError) as error:
            print(f"[Error] {error}")


if __name__ == "__main__":
    main()
