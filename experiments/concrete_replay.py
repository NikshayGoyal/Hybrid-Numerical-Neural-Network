"""One command to reproduce and check the locked concrete results."""
import argparse
from pathlib import Path

from experiments.concrete_check import verify
from experiments.concrete_final import final


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    folder = final(out=p.parse_args().out)
    verify(folder)
    print("Phase 3 replay complete. Results in", folder)
