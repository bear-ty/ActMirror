<h1 align="center">ActMirror</h1>

<p align="center"><strong>Agentic Real2Sim Reconstruction from Monocular Manipulation Videos</strong></p>

<p align="center">
  <a href="https://bear-ty.github.io/bear_ty/">Tianyu Xiong</a> &nbsp;·&nbsp;
  <a href="https://yeelou.github.io/">Yi Lu</a> &nbsp;·&nbsp;
  <a href="https://shenqiu.njucite.cn/">Qiu Shen<sup>*</sup></a> &nbsp;·&nbsp;
  <a href="https://cite.nju.edu.cn/People/Faculty/20190621/i5054.html">Xun Cao</a>
  <br>School of Electronic Science and Engineering, Nanjing University
  <br><sup>*</sup>Corresponding author
</p>

<p align="center">
  <a href="https://bear-ty.github.io/ActMirror_page/"><strong>Project page</strong></a> ·
  <a href="https://bear-ty.github.io/ActMirror_page/#explore">Interactive demo</a> ·
  <a href="https://bear-ty.github.io/ActMirror_page/media/film.mp4">Film</a>
</p>

![ActMirror reconstructs a hand carrying a can on a spatula from monocular video. A simulated Panda uses the recovered motion.](docs/overview.png)

**Turn one video into a workspace you can edit and motion a robot can reuse.** ActMirror pairs a hand estimator with a multimodal coding agent. For each video, the agent decides what to model, writes a solver and checks the fit from new viewpoints. It can revise the geometry, the solver or the checks themselves.

The spatula and can above move together, which helps the agent track them through a change of grip. ActMirror saves them as separate objects with their own trajectories. In simulation, the robot controls the spatula and the can is free to slide or fall.

We use recovered object paths to [coordinate two arms and train policies across layouts](https://bear-ty.github.io/ActMirror_page/#robots). In one video a person lifts a tumbler by the rim. In another, the tumbler serves as a pen holder. We combine the lift trajectory from the first with the shape from the second to [train a Panda arm to lift it by the sides](https://bear-ty.github.io/ActMirror_page/#tumbler-lift).

[Full setup](#reconstruction-setup) · [CPU example](#read-an-episode) · [Your first video](START_HERE.md) · [Installation](docs/setup.md) · [Episode API](.agents/skills/ego3r-reconstruct/references/episode.md) · [Resources](THIRD_PARTY_NOTICES.md)

## Reconstruction setup

Use Python 3.12 or 3.11, Git, Blender and an NVIDIA driver compatible with CUDA 12.8. Once you have the [private model files](docs/setup.md#hand-expert), run one command from the repository root. Replace both example paths.

```sh
python tools/setup_reconstruction.py --assets "/path/to/assets" --blender "/path/to/blender"
```

This creates an isolated environment, installs ActMirror, video and fitting tools, PyTorch and FAH-L's code, checks the model files and tests the included scene in Blender. The installer prints the activation command to use in each new shell.

- **First setup without weights?** Add `--defer-assets` to the command above. Activate the environment and [obtain FAH-L, SAM 3D Body and MANO](docs/setup.md#hand-expert) through your own accounts.
- **Already have the files?** The private folder should contain `fah-weights/`, `sam3d/` and `mano/`. Blender on PATH needs no `--blender` flag.
- **Original MANO v1.2 files?** Add `--mano-models "/path/to/mano_v1_2/models"` to convert trusted originals into a new `mano/` folder. Keep the originals separate.
- **Other platforms or CUDA versions?** See [installation options](docs/setup.md#installer). To inspect an Episode on a CPU, use the small example below.

## Read an Episode

In a fresh checkout, use Python 3.11 or 3.12. The included [synthetic scene](examples/push/scene.blend) shows a glove pushing a slider. Reading its motion takes only NumPy and ActMirror. It runs on CPU without Blender, weights or an agent.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/read_push.py
```

In PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Expect three phases, 80 mm of travel and 19 authored contact samples. See the [example generator](examples/make_push.py) for how the scene and trajectory are built.

```python
from ego3r.studio.delivery import load

ep = load("examples/push")
wrist = ep.wrist_track("R", relative_to="slider")
i = ep.index(18)
if wrist["valid"][i]:
    print(ep.phase_at(18)["description"])  # Push
    print(wrist["T"][i, :3, 3])            # metres in the slider frame
```

## Reconstruct your video

1. Activate the reconstruction environment and run `python -m ego3r.studio doctor`. Verify Blender, FAH-L, SAM 3D Body and MANO.
2. Open a fresh multimodal coding session in the repository. Paste the [starter prompt](START_HERE.md) with a video path and a new output directory. The agent uses the [Skill](.agents/skills/ego3r-reconstruct/SKILL.md) to inspect the recording, build and test the scene, and revise its code.

Use an egocentric or external view. Supply calibration or a known dimension if available. By default the agent preserves credible hand poses as it fits the scene. It can use the shape of a grasped object to correct an uncertain wrist depth. See [how this was evaluated](docs/research.md).

## What you receive

An Episode contains an editable `scene.blend`, `scene.json`, `motion.npz`, `task.json`, `quality.json` and `preview.mp4`. It places the camera, hands and objects on one timeline. Each run uses one hand representation, typically MANO or a Blender rig. The [Episode API](.agents/skills/ego3r-reconstruct/references/episode.md) explains the coordinates and review status.

```sh
python -m ego3r.studio inspect examples/push --frame 18
python -m ego3r.studio inspect examples/push --blend  # requires Blender
```

For simulation, check the scene scale and contacts, then choose a grasp for your robot. Configure collision shapes, physical parameters and a controller, and test the motion in your simulator. See the [MuJoCo examples and evaluation](docs/research.md).

## 🧭 Progress

- [x] Agent workspace, reconstruction Skill and optional hand experts
- [x] Editable scenes, synchronized hand and object motion, and review tools
- [x] Episode reader, synthetic example and automated tests
- [x] MuJoCo demonstrations of dual-arm coordination, policy learning and cross-video reuse
- [ ] Add full-body motion recovery
- [ ] Add retargeting to robotic hands

## Acknowledgments

We thank the teams behind [FAH](https://github.com/noahcao/FAH), [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [DINOv3](https://github.com/facebookresearch/dinov3), [MANO](https://mano.is.tue.mpg.de/), Blender and MuJoCo. See the [full credits and third-party terms](THIRD_PARTY_NOTICES.md) and [FAH weights license](licenses/FAH-WEIGHTS-LICENSE.txt).

## License

ActMirror's original code, documentation and synthetic example are available under [CC BY-NC 4.0](LICENSE). Give credit, link the license and indicate changes. Use is noncommercial. Third-party materials keep their own terms.

## Contact

For project and implementation questions, contact Tianyu Xiong at [tianyuxiong@smail.nju.edu.cn](mailto:tianyuxiong@smail.nju.edu.cn). For bugs and setup questions, please [open an issue](https://github.com/bear-ty/ActMirror/issues).
