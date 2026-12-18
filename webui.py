"""Gradio web UI for DeFormer (https://github.com/facebookresearch/DeFormer).

Lives in the launcher folder so the cloned `app` repo stays untouched.
"""
import subprocess
import tempfile
import time
from pathlib import Path

import gradio as gr
import soundfile as sf
import torch
from deformer import SLOT_NAMES, Separator, load_model, read_audio, write_audio
from deformer.model.blocks import JointFusionLayer
from deformer.model.layers import ResidualAttention, ResidualMLP
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "app" / "ckpt"
OUT_DIR = ROOT / "outputs"

MODELS = {
    "DeFormer-M (best quality)": "deformer_m.pt",
    "DeFormer-S (smaller, faster)": "deformer_s.pt",
    "DeFormer (paper)": "deformer_paper.pt",
    "DeFormer + adversarial fine-tuning (paper)": "deformer_paper_adv.pt",
}
DEFAULT_MODEL = next(iter(MODELS))
LABELS = {
    "drums": "Drums", "bass": "Bass", "vocals": "Vocals", "piano": "Piano",
    "ac_guitar": "Acoustic guitar", "e_guitar": "Electric guitar", "wind": "Wind",
    "pitched_perc": "Pitched percussion", "keys": "Keys", "sitar": "Sitar",
    "sfx": "SFX", "strings": "Strings",
}
STEMS = list(SLOT_NAMES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_loaded = {"file": None, "model": None}


# ---- Memory: upstream needs more than 25 GB of VRAM for a single 4 s window, because every layer
# processes all stems, frequency bands and time frames at once. These layers treat the rows of their
# first axis independently, so running them a few rows at a time gives the same result in far less memory.
def _in_chunks(fn, size, *tensors):
    """fn(*tensors), computed `size` rows of the first axis at a time."""
    n, out = tensors[0].shape[0], None
    for i in range(0, n, size):
        part = fn(*(t[i:i + size] for t in tensors))
        if out is None:
            out = part.new_empty((n, *part.shape[1:]))
        out[i:i + size] = part
    return out


def _patch_for_low_memory():
    attention, mlp, fuse = ResidualAttention.forward, ResidualMLP.forward, JointFusionLayer._fuse
    ResidualAttention.forward = lambda self, x: _in_chunks(lambda t: attention(self, t), 32, x)
    ResidualMLP.forward = lambda self, x: _in_chunks(
        lambda t: mlp(self, t), 65536, x.reshape(-1, x.shape[-1])).view(x.shape)
    JointFusionLayer._fuse = lambda self, x, skip: _in_chunks(lambda a, b: fuse(self, a, b), 1, x, skip)


_patch_for_low_memory()


def get_model(name):
    """Load a checkpoint, downloading it first if needed. Only one model is kept in memory."""
    filename = MODELS[name]
    if _loaded["file"] != filename:
        path = CKPT_DIR / filename
        if not path.exists():
            print(f"[DeFormer] Downloading {filename} ...")
            hf_hub_download("facebook/DeFormer", filename, local_dir=CKPT_DIR)
        _loaded.update(file=None, model=None)
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        print(f"[DeFormer] Loading {filename} on {DEVICE} ...")
        _loaded.update(model=load_model(path, DEVICE), file=filename)
    return _loaded["model"]


def load_audio(path):
    """Read any audio file; formats libsndfile cannot open (m4a, ...) go through ffmpeg."""
    try:
        wav, sr = read_audio(path)
    except sf.LibsndfileError:
        with tempfile.TemporaryDirectory() as tmp:
            decoded = Path(tmp) / "decoded.wav"
            result = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-c:a", "pcm_f32le", str(decoded)],
                capture_output=True, text=True, errors="replace")
            if result.returncode != 0:
                raise gr.Error(f"Could not read {Path(path).name}: {result.stderr.strip()[-300:]}")
            wav, sr = read_audio(decoded)
    if wav.shape[-1] == 0:
        raise gr.Error(f"{Path(path).name} contains no audio.")
    return wav[:2], sr  # the model is stereo; mono is duplicated by Separator


def separate_file(path, model, stems, overlap, fmt, out_dir, on_progress):
    """Separate one file and write the stems. Returns {stem: path}."""
    wav, sr = load_audio(path)
    separator = Separator(model, float(overlap))
    # Separator has no progress callback, so count the windows going through the model.
    n_model = round(wav.shape[-1] * separator.cfg.sample_rate / sr)
    total = len(separator._window_starts(max(n_model, separator.cfg.segment_samples)))
    done = 0

    def count(_module, inputs, _output):
        nonlocal done
        done += inputs[0].shape[0]
        on_progress(min(done / total, 1.0))

    hook = model.register_forward_hook(count)
    try:
        result = separator.separate(wav, sr, stems)
    except torch.cuda.OutOfMemoryError:
        raise gr.Error("Out of GPU memory. Close other apps that use the GPU, or use DeFormer-S.")
    finally:
        hook.remove()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()  # leave the memory to other apps between jobs

    subtype = "FLOAT" if fmt == "wav" else "PCM_24"
    paths = {}
    for name, stem in result.items():
        paths[name] = out_dir / f"{out_dir.name}_{name}.{fmt}"
        write_audio(paths[name], stem, sr, subtype)
    return {name: str(p) for name, p in paths.items()}


def new_run_dir():
    """Create a fresh outputs/<timestamp> folder."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir, n = OUT_DIR / stamp, 1
    while run_dir.exists():
        n += 1
        run_dir = OUT_DIR / f"{stamp}-{n}"
    run_dir.mkdir(parents=True)
    return run_dir


def separate(files, model_name, stems, overlap, fmt, progress=gr.Progress()):
    """Separate every file into outputs/<timestamp>/<song>/<song>_<stem>. Returns a list of (song, {stem: path})."""
    if not files:
        raise gr.Error("Please add an audio file.")
    if not stems:
        raise gr.Error("Please select at least one stem.")
    stems = [s for s in STEMS if s in stems]
    progress(0, desc="Loading model")
    model = get_model(model_name)
    run_dir = new_run_dir()
    results, used = [], set()
    for i, path in enumerate(files):
        song = base = Path(path).stem[:80].strip(" .") or "audio"  # keep Windows paths short
        n = 1
        while song.lower() in used:  # two inputs with the same name
            n += 1
            song = f"{base}-{n}"
        used.add(song.lower())
        desc = f"Separating {song}" + (f" ({i + 1}/{len(files)})" if len(files) > 1 else "")
        paths = separate_file(path, model, stems, overlap, fmt, run_dir / song,
                              lambda f, i=i, desc=desc: progress((i + f) / len(files), desc=desc))
        results.append((song, paths))
    return results


def run_single(audio, model_name, stems, overlap, fmt, progress=gr.Progress()):
    """One file -> one player per stem; players of unselected stems are hidden."""
    [(_, paths)] = separate([audio] if audio else [], model_name, stems, overlap, fmt, progress)
    return [gr.Audio(value=paths.get(s), visible=s in paths) for s in STEMS]


def run_batch(files, model_name, stems, overlap, fmt, progress=gr.Progress()):
    """Several files -> a flat list of stem files."""
    results = separate(files, model_name, stems, overlap, fmt, progress)
    return [p for _, paths in results for p in paths.values()]


with gr.Blocks(title="DeFormer") as demo:
    gr.Markdown(
        "# DeFormer: music separation into 12 stems\n"
        f"Running on **{DEVICE}**. Every result is also saved in the launcher's `outputs` folder. "
        "Model and code are licensed CC-BY-NC 4.0 (non-commercial use)."
    )
    with gr.Accordion("Settings", open=True):
        with gr.Row():
            model_in = gr.Dropdown(list(MODELS), value=DEFAULT_MODEL, label="Model",
                                   info="Models other than DeFormer-M are downloaded the first time you use them.")
            fmt_in = gr.Radio([("WAV (32-bit float)", "wav"), ("FLAC (24-bit)", "flac")], value="wav",
                              label="Output format")
        stems_in = gr.CheckboxGroup([(LABELS.get(s, s), s) for s in STEMS], value=STEMS, label="Stems to save")
        overlap_in = gr.Slider(0, 0.9, value=0.5, step=0.05, label="Window overlap",
                               info="Higher is smoother between windows, but slower.")
    settings = [model_in, stems_in, overlap_in, fmt_in]

    with gr.Tab("Single song"):
        audio_in = gr.Audio(type="filepath", label="Song", sources=["upload"])
        single_btn = gr.Button("Separate", variant="primary")
        players = []
        for row in range(0, len(STEMS), 3):
            with gr.Row():
                for s in STEMS[row:row + 3]:
                    players.append(gr.Audio(type="filepath", label=LABELS.get(s, s), interactive=False))
        # One shared concurrency_id: both tabs use the same model, so only one job runs at a time.
        single_btn.click(run_single, [audio_in, *settings], players, api_name="separate",
                         concurrency_id="model", concurrency_limit=1)
    with gr.Tab("Batch"):
        files_in = gr.File(file_count="multiple", file_types=["audio"], label="Songs")
        batch_btn = gr.Button("Separate all", variant="primary")
        files_out = gr.File(file_count="multiple", label="Stems")
        batch_btn.click(run_batch, [files_in, *settings], files_out, api_name="separate_batch",
                        concurrency_id="model", concurrency_limit=1)

if __name__ == "__main__":
    get_model(DEFAULT_MODEL)
    demo.queue().launch(server_name="127.0.0.1", allowed_paths=[str(OUT_DIR)])
