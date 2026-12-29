<h1 align="center">ActMirror</h1>

<p align="center"><strong>Agentic Real2Sim Reconstruction from Monocular Manipulation Videos</strong></p>

<p align="center">
  <a href="https://bear-ty.github.io/bear_ty/">Tianyu Xiong</a> &nbsp;·&nbsp;
  <a href="https://yeelou.github.io/">Yi Lu</a> &nbsp;·&nbsp;
  <a href="https://shenqiu.njucite.cn/">Qiu Shen</a> &nbsp;·&nbsp;
  <a href="https://cite.nju.edu.cn/People/Faculty/20190621/i5054.html">Xun Cao</a>
  <br>School of Electronic Science and Engineering, Nanjing University
</p>

<p align="center">
  <a href="https://bear-ty.github.io/ActMirror_page/"><strong>Project page</strong></a> ·
  <a href="https://bear-ty.github.io/ActMirror_page/files/paper.pdf">Paper</a> ·
  <a href="https://bear-ty.github.io/ActMirror_page/#explore">Interactive demo</a> ·
  <a href="https://bear-ty.github.io/ActMirror_page/media/film.mp4">Film</a> ·
  <a href="#citation">BibTeX</a>
</p>

![ActMirror reconstructs a hand carrying a can on a spatula from monocular video. A simulated Panda uses the recovered motion.](docs/overview.png)

**Turn a single video into a scene you can edit and motion you can query.** ActMirror gives a multimodal coding agent the tools to reconstruct hands, objects, cameras and their surroundings on a shared timeline. The agent chooses which motions to fit together, writes and tests its own solver, and revises the geometry after visual checks. In the example above, the spatula and can move together but remain independently editable.

In [robot simulations](https://bear-ty.github.io/ActMirror_page/#robots), we use the recovered paths to coordinate two arms and train robots to carry the can. For the [tumbler lift](https://bear-ty.github.io/ActMirror_page/#tumbler-lift), we train a Panda arm using the shape of a pen holder from one video and the lifting motion of the same vessel from another.

[Quick start](#read-an-episode) · [Your first video](START_HERE.md) · [Installation](docs/setup.md) · [Episode API](.agents/skills/ego3r-reconstruct/references/episode.md) · [Resources](THIRD_PARTY_NOTICES.md)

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

1. [Install Blender and set up the tools](docs/setup.md). Run `python -m ego3r.studio doctor` from this checkout.
2. For the paper configuration, obtain [FAH-L](https://huggingface.co/noahcao/FAH), [SAM 3D Body support files](https://huggingface.co/facebook/sam-3d-body-dinov3) and [MANO](https://mano.is.tue.mpg.de/) under your own access. Follow the [hand expert setup](docs/setup.md#hand-expert). We distribute no pretrained weights or MANO files.
3. Open a fresh multimodal coding session in the repository. Paste the [starter prompt](START_HERE.md) with a video path and a new output directory. The agent uses the [Skill](.agents/skills/ego3r-reconstruct/SKILL.md) to inspect the recording, build and test the scene, and revise its code.

Use an egocentric or external view. Supply calibration or a known dimension if available. By default the agent preserves credible hand poses as it fits the scene. It can use the shape of a grasped object to correct an uncertain wrist depth. See [how this was evaluated](docs/research.md).

## What you receive

An Episode contains an editable `scene.blend`, `scene.json`, `motion.npz`, `task.json`, `quality.json` and `preview.mp4`. It places the camera, hands and objects on one timeline. Each run uses one hand representation, typically MANO or a Blender rig. The [Episode API](.agents/skills/ego3r-reconstruct/references/episode.md) explains the coordinates and review status.

```sh
python -m ego3r.studio inspect examples/push --frame 18
python -m ego3r.studio inspect examples/push --blend  # requires Blender
```

Scale and hidden motion can be ambiguous. Inspect contact and review notes before reuse. Robot execution requires a downstream controller and physical validation. See the [research settings](docs/research.md).

## 🧭 Progress

- [x] Agent workspace, reconstruction Skill and optional hand experts
- [x] Editable scenes, synchronized hand and object motion, and review tools
- [x] Episode reader, synthetic example and automated tests
- [x] Demonstrations of motion reuse in MuJoCo
- [ ] Extend reconstruction to full-body human motion
- [ ] Let the agent retarget motion directly to robot embodiments

## Acknowledgments

We thank the teams behind [FAH](https://github.com/noahcao/FAH), [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [DINOv3](https://github.com/facebookresearch/dinov3), [MANO](https://mano.is.tue.mpg.de/), Blender and MuJoCo. See the [full credits and third-party terms](THIRD_PARTY_NOTICES.md) and [FAH weights license](licenses/FAH-WEIGHTS-LICENSE.txt).

## License

ActMirror's original code, documentation and synthetic example are available under [CC BY-NC 4.0](LICENSE). Give credit, link the license and indicate changes. Use is noncommercial. Third-party materials keep their own terms.

## Citation

[Download BibTeX](CITATION.bib)

```bibtex
@misc{xiong2026actmirror,
  title  = {{ActMirror}: Agentic Real2Sim Reconstruction from Monocular Manipulation Videos},
  author = {Tianyu Xiong and Yi Lu and Qiu Shen and Xun Cao},
  year   = {2026},
  url    = {https://bear-ty.github.io/ActMirror_page/},
  note   = {Technical report, Nanjing University}
}
```

## Contact

For research questions, contact Tianyu Xiong at [tianyuxiong@smail.nju.edu.cn](mailto:tianyuxiong@smail.nju.edu.cn). For bugs and setup questions, please [open an issue](https://github.com/bear-ty/ActMirror/issues).
