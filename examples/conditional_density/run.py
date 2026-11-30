"""Run the BSD-3-Clause synthetic LiF conditional-density example."""

import argparse
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from exciview.conditional_cli import main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    prefix = args.output_directory / "conditional-density"
    inputs = HERE / "input"
    raise SystemExit(main([
        "run", "--source", str(inputs), "--orbitals", str(inputs / "orbitals"),
        "--state", "0", "--fix", "hole", "--atom", "2", "--offset", "0.28", "0", "0",
        "--output-prefix", str(prefix), "--write-cube", "--crop-cells", "1", "1", "1",
    ]))
