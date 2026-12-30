"""Fetches the fine-tuned weights from a private Hugging Face model repository, for the online demo.

Without the setting SADA_WEIGHTS nothing happens and the app uses the local folders. The repository stays private because the training
data is for non-commercial use without redistribution: visitors use the models through the page and cannot download them.
"""
import os

import runtime as rt


def fetch_weights():
    repository = os.environ.get("SADA_WEIGHTS")
    if repository:
        from huggingface_hub import snapshot_download
        snapshot_download(repository, local_dir=rt.ROOT, allow_patterns=["models/*", "data_local/*"])      # reads the token from HF_TOKEN
