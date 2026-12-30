"""The online demo on Modal (modal.com): one small CPU machine that sleeps when nobody uses it.

    python tools/build_public.py                     # the files of the demo, in data_local/public/demo
    modal run tools/modal_demo.py::upload_weights    # once; the weights go to a private volume
    modal deploy tools/modal_demo.py

Visitors use the models through the page. The weights cannot be downloaded: their training data is for non-commercial use without
redistribution. There is no GPU, so the agent tab shows saved runs. Uploaded reviews stay in the memory of the machine.
"""
from pathlib import Path

import modal

FOLDER = Path(__file__).resolve().parent.parent
SITE, WEIGHTS = "/root/sada", "/weights"
MODELS = ["models/task_a", "models/task_b", "models/task_c", "data_local/models_en"]      # the café models are not online

app = modal.App("sada")
volume = modal.Volume.from_name("sada-weights", create_if_missing=True)
if modal.is_local():
    demo = FOLDER / "data_local" / "public" / "demo"
    image = (modal.Image.debian_slim(python_version="3.11")
             .pip_install_from_requirements(str(demo / "requirements.txt"), extra_index_url="https://download.pytorch.org/whl/cpu")
             .run_commands("python -c \"from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-small')\"")
             .env({"SADA_ONLINE": "1", "ABSA_ROOT": SITE, "HF_HUB_OFFLINE": "1", "GRADIO_ANALYTICS_ENABLED": "False"})
             .add_local_dir(str(demo), SITE))
else:
    image = None


@app.function(image=image, volumes={WEIGHTS: volume.read_only()}, cpu=(1, 4), memory=4096, timeout=3600, scaledown_window=120,
              max_containers=1)      # one machine: an uploaded file lives in its memory, and the cost has a ceiling
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    import sys

    import torch
    torch.set_num_threads(4)
    for name in ("models", "data_local"):
        link = Path(SITE) / name
        if not link.exists():
            link.symlink_to(Path(WEIGHTS) / name)
    sys.path.insert(0, f"{SITE}/app")
    import app as sada
    return sada.web_app()


@app.local_entrypoint()
def upload_weights():
    with volume.batch_upload(force=True) as batch:
        for name in MODELS:
            batch.put_directory(FOLDER / name, f"/{name}")
