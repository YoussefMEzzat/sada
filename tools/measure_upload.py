"""Measure the upload path end to end on this machine (real models, real reviews from data/hard_sample.parquet).

    python tools/measure_upload.py 300 --device cpu

Prints one JSON line. Run every size in its own process: peak RAM is the peak of the whole process.
The reviews are read locally and nothing about their text is printed or saved.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("n_reviews", type=int)
parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
args = parser.parse_args()
if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"     # before torch is imported

import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

import runtime as rt  # noqa: E402
import upload as up  # noqa: E402

assert rt.DEVICE.type == args.device, f"Expected {args.device}, got {rt.DEVICE}"


def peak_mb():
    """Peak physical memory of this process. Windows reports it; elsewhere ru_maxrss is in KB (Linux)."""
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return info.peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


t0 = time.perf_counter()
from sentence_transformers import SentenceTransformer  # noqa: E402

pipeline = rt.ABSAPipeline(rt.MODELS_DIR)
encoder = SentenceTransformer(rt.E5_NAME, device=str(rt.DEVICE))
load_s, loaded_mb = time.perf_counter() - t0, peak_mb()
sample = pd.read_parquet(rt.DATA_DIR / "hard_sample.parquet").sample(frac=1, random_state=rt.SEED)
table = pd.DataFrame({"review": sample.body, "hotel": sample.hotel, "rating": sample.rating})
data = table.head(2 * args.n_reviews).to_csv(index=False).encode("utf-8-sig")

session = up.UploadSession()
t0 = time.perf_counter()
rows, _ = up.parse_file(data, "reviews.csv")
prepared = up.prepare_reviews(up.build_frame(rows), "review", "hotel", "rating", limit=args.n_reviews)
analysis = session.run(prepared, pipeline, encoder, "")
up.dashboard_data(analysis, up.entity_names(analysis)[0])
up.export_csv(analysis)
total_s = time.perf_counter() - t0
print(json.dumps({
    "device": args.device, "reviews": prepared.counts["analysed"], **analysis.counts, "total_s": round(total_s, 1),
    "s_per_review": round(total_s / args.n_reviews, 3), "model_load_s": round(load_s, 1),
    "ram_after_load_mb": round(loaded_mb), "peak_ram_mb": round(peak_mb()),
    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if args.device == "cuda" else None,
    "cpu_threads": torch.get_num_threads()}))
session.close()
