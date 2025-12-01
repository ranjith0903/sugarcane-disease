import os
import subprocess
import sys

SLUG = os.environ.get("SUGARCANE_DATASET_SLUG", "nirmalsankalana/sugarcane-leaf-disease-dataset")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    print(f"Downloading Kaggle dataset: {SLUG}")
    # Prefer kaggle.exe from the current venv if present, else fall back to 'kaggle' on PATH
    venv_kaggle = os.path.join(sys.prefix, "Scripts", "kaggle.exe")
    kaggle_cmd = venv_kaggle if os.path.exists(venv_kaggle) else "kaggle"
    try:
        subprocess.check_call([kaggle_cmd, "datasets", "download", "-d", SLUG, "-p", RAW_DIR, "--unzip"])
        print("Download complete.")
        print(f"Files saved under: {RAW_DIR}")
    except subprocess.CalledProcessError as e:
        print("Failed to download dataset via Kaggle CLI.")
        print(e)
        sys.exit(1)


if __name__ == "__main__":
    main()
