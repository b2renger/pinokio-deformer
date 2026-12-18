module.exports = {
  requires: {
    bundle: "ai"
  },
  run: [
    // Clone the DeFormer repository
    {
      when: "{{!exists('app')}}",
      method: "shell.run",
      params: {
        message: [
          "git clone https://github.com/facebookresearch/DeFormer app",
        ]
      }
    },
    // Install torch first: DeFormer depends on torch, and installing it afterwards
    // would pull a second (wrong) build of it from PyPI
    {
      method: "script.start",
      params: {
        uri: "torch.js",
        params: {
          venv: "env",
          path: "app",
        }
      }
    },
    // Install the deformer package (editable) and the web UI dependencies
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          "uv pip install -e . -r ../requirements.txt",
        ]
      }
    },
    // Download the recommended checkpoint (the web UI fetches the others when they are selected)
    {
      method: "hf.download",
      params: {
        path: "app",
        _: ["facebook/DeFormer", "deformer_m.pt"],
        "local-dir": "ckpt"
      }
    }
  ]
}
