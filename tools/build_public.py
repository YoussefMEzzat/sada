"""Builds the two public copies of Sada: the GitHub repository and the online demo (tools/modal_demo.py).

    python tools/build_public.py [folder]        (default: data_local/public)

Only the files listed here are copied, and only their committed version. Left out on purpose: hotel review text (HARD), SemEval text, student
IDs, all weights and the course project, which has its own repository. An existing .git folder in the target stays.
"""
import fnmatch
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ["app/*", "demo_en/*", "outputs/metrics.json", "docs/week2_test_results.json", "docs/cafe_training_results.json"]
GITHUB = [*APP, "README.md", "requirements.txt", ".gitignore", "docs/CAFE_LABELING_GUIDE.md", "docs/CAFE_RESULTS.md", "docs/ENGLISH_DEMO.md",
          "docs/WEEK2_RESULTS.md", "docs/*_results.json", "docs/screenshots/app_*.jpg", "tests/*",
          "tools/build_english_demo.py", "tools/build_public.py", "tools/cafe_labels.py", "tools/measure_*.py", "tools/modal_demo.py", "tools/test_*.py", "tools/train_*.py"]
PACKAGES = ["gradio", "matplotlib", "numpy", "openpyxl", "pandas", "psutil", "rank-bm25", "RapidFuzz", "safetensors", "scikit-learn", "scipy", "sentence-transformers",
            "tokenizers", "torch", "transformers", "huggingface_hub"]      # what the app imports without the language model

def copy(patterns, target):
    tracked = subprocess.check_output(["git", "-C", str(ROOT), "-c", "core.quotepath=off", "ls-files"], text=True, encoding="utf-8").splitlines()
    target.mkdir(parents=True, exist_ok=True)
    for old in target.iterdir():
        if old.name != ".git":
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    files = [f for f in tracked if any(fnmatch.fnmatch(f, p) for p in patterns)]
    for name in files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(subprocess.check_output(["git", "-C", str(ROOT), "show", f"HEAD:{name}"]))
    print(f"{target}: {len(files)} files, {sum((target / f).stat().st_size for f in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data_local" / "public"
    copy(GITHUB, folder / "sada")
    copy(APP, folder / "demo")
    pins = [line.split("#")[0].strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    pins = [p for p in pins if p.split("==")[0] in PACKAGES]
    assert len(pins) == len(PACKAGES), "a package is missing from requirements.txt"
    (folder / "demo" / "requirements.txt").write_text("\n".join(pins) + "\n", encoding="utf-8", newline="\n")
