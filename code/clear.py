from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parent

GENERATED_DIRS = [
    ROOT / "results",
    ROOT / "data" / "processed",
    ROOT / "vae" / "results",
]


def remove(path):
    if path.exists():
        shutil.rmtree(path)
        print(f"removed {path.relative_to(ROOT)}")


def main():
    for path in GENERATED_DIRS:
        remove(path)
    for path in ROOT.rglob("__pycache__"):
        remove(path)


if __name__ == "__main__":
    main()
