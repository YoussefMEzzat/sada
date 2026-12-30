"""Builds the two public copies of Sada: the GitHub repository and the Hugging Face Space.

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
          "tools/build_english_demo.py", "tools/build_public.py", "tools/cafe_labels.py", "tools/measure_*.py", "tools/test_*.py", "tools/train_*.py"]
PACKAGES = ["matplotlib", "numpy", "openpyxl", "pandas", "rank-bm25", "RapidFuzz", "safetensors", "scikit-learn", "scipy", "sentence-transformers",
            "tokenizers", "torch", "transformers", "huggingface_hub"]      # what the app imports without the language model
GRADIO = next(line.split("==")[1] for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if line.startswith("gradio=="))
SPACE_README = f"""---
title: Sada - Customer Review Intelligence
emoji: 📊
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: {GRADIO}
python_version: "3.11"
app_file: app/app.py
pinned: false
short_description: What customers say, how they feel, what to fix first
---

# Sada: Arabic & English customer review intelligence

Paste a review or upload a CSV file: Sada finds the topics, the sentiment of each one and what to fix first.
Code, results and limits: [github.com/YoussefMEzzat/sada](https://github.com/YoussefMEzzat/sada)

* This free machine has no GPU. The models that read reviews run live; the answers of the AI agents are saved runs.
* A research and portfolio demo: the models were trained on data for non-commercial use.
* Demo reviews: PT-EN Zomato dataset (Silva, De Olival, Branco, Mendonça, Mostafa and Morgado-Dias, https://doi.org/10.17632/448d7kts3k.1),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Restaurant names were replaced.
"""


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
    copy(APP, folder / "space")
    pins = [line.split("#")[0].strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    pins = [p for p in pins if p.split("==")[0] in PACKAGES]
    assert len(pins) == len(PACKAGES), "a package is missing from requirements.txt"
    write = {"README.md": SPACE_README, "requirements.txt": "\n".join(["--extra-index-url https://download.pytorch.org/whl/cpu", *pins]) + "\n"}
    for name, text in write.items():
        (folder / "space" / name).write_text(text, encoding="utf-8", newline="\n")
