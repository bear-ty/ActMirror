# Installation and quick checks

Use a full checkout for agent work. Keep `.agents`, examples and documentation next to the Python source. A Python-only wheel can expose the library without this material. Commands assume a shell at the checkout root and Python 3.11 or 3.12. The CLI spelling `actmirror` after installation is equivalent to `python -m ego3r.studio`.

| Goal | Add to the previous layer as needed |
|---|---|
| Read and inspect an Episode | A virtual environment, this package and NumPy. Works on CPU. |
| Check the saved scene, extract meshes or render | A local Blender executable with its bundled Python. A GPU is optional for the included example. |
| Use video, fitting and visual helpers | SciPy, one OpenCV build and PyAV with libx264 or an appropriate FFmpeg executable. Some differentiable solvers also need PyTorch. |
| Use the preferred hand expert | FAH, compatible PyTorch and torchvision, smplx, licensed MANO files, FAH weights and two SAM 3D Body support files. |
| Run an agent-led task | A separate multimodal agent session with image access, permission to write and execute trusted code, source video and writable job storage. Choose only the dependencies required for your task. |

## Reader

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m ego3r.studio doctor
python examples/read_push.py
python -m unittest ego3r.studio.test_delivery ego3r.studio.test_bundle ego3r.studio.test_wrist
```

PowerShell activation is `.\.venv\Scripts\Activate.ps1`. You can also invoke the environment's Python directly. Check `package` and `interpreter` in the doctor output from the working directory the agent will actually use. Start a clean shell if another checkout shadows this installation. `doctor` checks paths and import availability without loading a model. Missing optional files are normal for the reader.

## Blender and video

Set `EGO_BLENDER` to the full executable path or put `blender` on PATH. Use `export EGO_BLENDER="/path/to/blender"` in a POSIX shell or `$env:EGO_BLENDER="C:\path\to\blender.exe"` in PowerShell. Blender 2.91.0 is the compatibility reference for the saved-scene tests and synthetic generator. Newer versions may need animation or rendering API changes. Check the exact build before using it on a project. Use an isolated environment for old software and open trusted project files only.

```sh
python -m ego3r.studio inspect examples/push --blend
python -m pip install -e ".[vision]"
python -m unittest discover -s ego3r/studio -t .
```

Check that the replay reports 36 frames, 19 contact points and a Slider edit. The glove has one active hand. The hidden second slot preserves mesh topology for the scanner. Exact contact with the slider can produce triangle hits at floating-point precision. A full audit should still request review of this unscored example.

Test discovery skips optional groups when their dependencies are missing. An optional example rebuild is `python examples/make_push.py NEW_FOLDER`. It requires Blender, OpenCV and PyAV with libx264. Use a fresh destination. Rebuilds may vary by renderer and local file metadata. Inspect saved projects for paths before sharing them.

The vision extra installs `opencv-python`. If using a headless environment, install SciPy, `opencv-python-headless` and PyAV separately in place of that extra. Avoid installing multiple distributions providing `cv2` in a single environment. FAH's upstream requirements can bring in the standard OpenCV build. A separate expert environment is useful when requirements conflict. Install this checkout there too.

## Hand expert

**FAH-L is selected as `--model fah`.** The adapter uses that name by default. `--model fah-s` is the optional smaller network. Add `--parameters` explicitly when you want replayable MANO initialization. The default observation path alone cannot supply those fitted parameters.

The following is an optional POSIX example. Use absolute paths outside the repository. Keep credentials and weights private. Check the [third-party terms](third-party.md) first. Use the [PyTorch selector](https://pytorch.org/get-started/locally/) to install a compatible torch and torchvision pair for your platform. A CUDA-capable GPU is recommended for FAH-L. The adapter defaults to `cuda`. No particular GPU memory minimum has been certified.

```sh
export ASSETS="/absolute/private/asset-directory"
export FAH_SRC="/absolute/path/to/FAH"
export EGO_FAH="$ASSETS/fah-weights"
export EGO_SAM3D="$ASSETS/sam3d"
export EGO_MANO="$ASSETS/mano"
git clone https://github.com/noahcao/FAH.git "$FAH_SRC"
python -m pip install -e "$FAH_SRC"
python -m pip install -e . av
```

For a reproducible experiment record the upstream revision, resource hashes and environment. Use the upstream [FAH instructions](https://github.com/noahcao/FAH) with the [weight repository](https://huggingface.co/noahcao/FAH). Use the official `hf` CLI. First read the [FAH weights license](../licenses/FAH-WEIGHTS-LICENSE.txt), request access to [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3) and accept its terms in your own account. Run `hf auth login` locally if required. The two support files below are sufficient for this adapter. A full SAM network checkpoint is unnecessary. Obtain MANO v1.2 from [the model provider](https://mano.is.tue.mpg.de/) after accepting the [MANO license](https://mano.is.tue.mpg.de/license.html). Keep model files, converted copies and access credentials outside this checkout. Replace the source model directory in the last command with the folder containing both original pickle files. Only convert trusted files.

```sh
hf download noahcao/FAH --include "fah/*" "shared/*" --local-dir "$EGO_FAH"
python -c "import fah,os; fah.download_sam3d(os.environ['EGO_SAM3D'])"
python "$FAH_SRC/bench/convert_mano.py" "/path/to/mano_v1_2/models" "$EGO_MANO"
python -m ego3r.studio doctor
```

Use the DINOv3-compatible SAM 3D Body configuration expected by FAH. The upstream helper obtains the configuration and MHR asset. An already configured installation can simply set the three variables. The expected files for this adapter are

```text
EGO_FAH/
  fah/        config.json  model.pt  contact.pt  contact_video.pt
  shared/     detector.pt  mesh_fitter.pt  video_refiner.pt
EGO_SAM3D/
  model_config.yaml
  assets/mhr_model.pt
EGO_MANO/
  MANO_LEFT.pkl  MANO_RIGHT.pkl
```

If you need the small model, also obtain `fah-s/*`. Use `python -m ego3r.studio.fah_video --help` to inspect the adapter without running inference. For an actual authorized video, choose a new output filename.

```sh
python -m ego3r.studio.fah_video INPUT.mp4 seed.npz --model fah --parameters
```

With known pinhole intrinsics, add `--intrinsics FX FY CX CY` in pixels at the decoded size. For source timestamps use `--clock clock.npy`, one int64 nanosecond value per decoded frame. Otherwise the adapter assumes nominal constant frame rate. [Read the seed guide](../.agents/skills/ego3r-reconstruct/references/wrist.md#seeds) before using fitted states. Verify `fit_valid` coverage, hand identity, temporal alignment, crop and camera before trusting the output. Save the seed separately from the delivered motion.

**Reference environment.** The research adapters were used with Python 3.12, NumPy 1.26.4, SciPy 1.15.3, OpenCV 4.11, PyAV 13.1, PyTorch 2.10.0 with CUDA 12.8, torchvision 0.25.0, smplx 0.1.28, timm 1.0.29 and FAH 1.0.0. These are reference versions, not a complete lockfile. The parameter path reads internal FAH fitting state. A change upstream can leave valid image observations but no replayable fits. Inspect the installed source and verify replay before interpreting results.

## Optional alternatives

- [WiLoR-mini](https://github.com/warmshao/WiLoR-mini) can provide per-image estimates. The local adapter also uses FAH's hand detector and a licensed right MANO model. Install the upstream Python package in a compatible environment. Obtain authorized files from [WiLoR-mini resources](https://huggingface.co/warmshao/WiLoR-mini). Set `EGO_WILOR` to a directory containing `pretrained_models/wilor_final.ckpt` and place `mano_mean_params.npz` in `EGO_MANO`. Supply `--detector` or set `EGO_FAH` as above. Run `python -m ego3r.studio.wilor_video --help`. Resolve track identity separately.
- [SAM 2](https://huggingface.co/facebook/sam2.1-hiera-small) is an optional segmentation aid. Use a compatible Transformers installation with `Sam2VideoModel` and `Sam2VideoProcessor`, local model and processor files, OpenCV and CUDA. The `segment` helper accepts `WEIGHTS WORK PLAN.json`. In a fresh WORK, `rgb.zip` must contain only sequential RGB JPEGs named `000.jpg` onward. A plan has a zero-based `frame` and `boxes` mapping names to pixel `[x0,y0,x1,y1]`. The helper writes `tracks.npz` with bit-packed masks. Check propagation across occlusions. This separate tracker has no role in installing the two FAH support files.

## Start work

Use [the starter prompt](../START_HERE.md). Decide which sources and tools are permitted before launching the agent. Keep output outside the input directory. The recorder and review controls are documented in the [workspace guide](../.agents/skills/ego3r-reconstruct/references/workspace.md). There is no hosted API key or bundled agent runtime.
