# DeFormer — Pinokio launcher

1-click launcher for [DeFormer](https://github.com/facebookresearch/DeFormer) (Meta), a music source separation model. It splits a song into 12 stems:

drums, bass, vocals, piano, acoustic guitar, electric guitar, wind, pitched percussion, keys, sitar, SFX, strings

This is an unofficial community launcher, not affiliated with Meta.

The upstream project only ships a command line. This launcher adds a small Gradio web UI (`webui.py`). It lives in the launcher folder, so the cloned `app` repo is not modified.

## How to use

1. **Install**: clones the repo into `app/`, creates the `app/env` virtual environment, installs PyTorch for your GPU, and downloads the DeFormer-M checkpoint (610 MB) from [Hugging Face](https://huggingface.co/facebook/DeFormer) into `app/ckpt/`.
2. **Start**: loads the model (on the GPU if PyTorch supports it, otherwise on the CPU) and opens the web UI.
3. **Single song** tab: add a song and click **Separate**. You get one player per stem.
4. **Batch** tab: add several songs and download all the stems.

Every result is also saved as `outputs/<timestamp>/<song>/<song>_<stem>.wav`. **Open separated stems** in the sidebar opens that folder.

All 12 stems are always written unless you deselect some. A stem for an instrument that is not in the song is mostly silence or faint bleed.

### Settings

| Setting | Default | Notes |
|---|---|---|
| Model | DeFormer-M | The other three checkpoints are downloaded the first time you select them |
| Stems to save | all 12 | The model always computes all of them, so selecting fewer does not make it faster |
| Window overlap | 0.5 | The song is processed in 4-second windows. More overlap is smoother but slower |
| Output format | WAV (32-bit float) | FLAC (24-bit) gives smaller files |

| Model | File | Size | Average cSDR on MoisesDB (upstream figures) |
|---|---|---|---|
| DeFormer-M | `deformer_m.pt` | 610 MB | 5.29 dB |
| DeFormer-S | `deformer_s.pt` | 184 MB | 4.93 dB |
| DeFormer + adversarial fine-tuning (paper) | `deformer_paper_adv.pt` | 623 MB | 4.62 dB |
| DeFormer (paper) | `deformer_paper.pt` | 623 MB | 4.40 dB |

## Speed and memory

Measured on an RTX 5090 with a 4-minute song, all 12 stems and the default overlap:

| Model | Time | GPU memory used by the app |
|---|---|---|
| DeFormer-M | 5 min 25 s | about 9 GB |
| DeFormer-S | 2 min 6 s | about 6 GB |

- **Use a GPU.** On a CPU, DeFormer-S took about 95 seconds per 4-second window, which is more than 3 hours for a 4-minute song.
- **Lower memory use than upstream.** Upstream code needs more than 25 GB of GPU memory for a single window, even with DeFormer-S. `webui.py` runs the attention, MLP and fusion layers a few rows at a time instead. The rows are independent, so the output is the same up to floating-point rounding.

## Platform notes

- Tested on Windows 11 with an NVIDIA GPU only. The Linux, macOS and AMD paths have not been tested.

- Upstream supports Linux and Apple Silicon through [pixi](https://pixi.sh). This launcher uses a `uv` virtual environment instead, so that it also works on Windows.
- It installs PyTorch 2.7.0 (CUDA 12.8 on NVIDIA, ROCm 6.3 on AMD Linux, CPU elsewhere). Upstream measured its published scores with PyTorch 2.15.0.
- Apple Silicon and AMD on Windows run on the CPU, which is slow.
- Intel Macs are not supported: DeFormer needs PyTorch 2.6 or newer, which has no Intel Mac build.

## API

The web UI exposes two Gradio endpoints:

- `/separate`: inputs `(audio, model, stems, overlap, format)`. Returns 12 values, one per stem in the order listed below. Stems you did not request are empty.
- `/separate_batch`: the same inputs, with a list of files first. Returns a flat list of stem files.

| Input | Values |
|---|---|
| `model` | `"DeFormer-M (best quality)"`, `"DeFormer-S (smaller, faster)"`, `"DeFormer (paper)"`, `"DeFormer + adversarial fine-tuning (paper)"` |
| `stems` | any of `drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings` |
| `overlap` | `0` to `0.9` |
| `format` | `"wav"`, `"flac"` |

Replace `http://127.0.0.1:7860` below with the URL Pinokio shows for the running app.

### Python

```python
# pip install gradio_client
from gradio_client import Client, handle_file

client = Client("http://127.0.0.1:7860/")
files = client.predict(
    [handle_file("song.wav")],
    "DeFormer-M (best quality)",
    ["vocals", "drums", "bass"],
    0.5,    # window overlap
    "wav",
    api_name="/separate_batch",
)
print(files)  # local paths of the stems
```

### JavaScript

```javascript
// npm install @gradio/client
import { Client, handle_file } from "@gradio/client";
import { readFile } from "node:fs/promises";

const client = await Client.connect("http://127.0.0.1:7860/");
const song = new Blob([await readFile("song.wav")]);
const result = await client.predict("/separate_batch", [
  [handle_file(song)], "DeFormer-M (best quality)", ["vocals", "drums", "bass"], 0.5, "wav",
]);
console.log(result.data[0].map((file) => file.url));
```

### cURL

```bash
URL=http://127.0.0.1:7860

# 1. upload the song
FILE=$(curl -s -F "files=@song.wav" $URL/gradio_api/upload | sed 's/\["\(.*\)"\]/\1/')

# 2. start the job
EVENT_ID=$(curl -s -X POST $URL/gradio_api/call/separate_batch -H "Content-Type: application/json" \
  -d "{\"data\": [[{\"path\": \"$FILE\", \"meta\": {\"_type\": \"gradio.FileData\"}}], \"DeFormer-M (best quality)\", [\"vocals\", \"drums\", \"bass\"], 0.5, \"wav\"]}" \
  | sed 's/.*"event_id":"\([^"]*\)".*/\1/')

# 3. read the result (the "data" line contains the URLs of the stems)
curl -s -N $URL/gradio_api/call/separate_batch/$EVENT_ID
```

### Command line (no UI)

The upstream command is installed in the launcher's environment too. It does not include the memory reduction described above, so it needs a GPU with well over 25 GB of memory:

```bash
cd app
env/Scripts/activate        # Windows (macOS/Linux: source env/bin/activate)
deformer-separate --ckpt ckpt/deformer_m.pt song.wav -o separated/
```

## Scripts

| Script | What it does |
|---|---|
| `install.js` | Clone the repo, install torch and dependencies, download DeFormer-M |
| `start.js` | Launch the web UI |
| `update.js` | `git pull` the launcher and the DeFormer repo, refresh dependencies |
| `reset.js` | Delete `app/` (repo, environment and checkpoints). `outputs/` is kept |

## License

DeFormer's code and checkpoints are licensed [CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only. See `app/LICENSE`.
