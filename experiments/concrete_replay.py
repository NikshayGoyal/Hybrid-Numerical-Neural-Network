"""One command to reproduce and check the locked concrete results."""
from experiments.concrete_check import verify
from experiments.concrete_final import final


if __name__ == "__main__":
    folder = final()
    verify(folder)
    print("Phase 3 replay complete. Results in", folder)
