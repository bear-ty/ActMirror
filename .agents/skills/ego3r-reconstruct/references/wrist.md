# Hand observations and wrists

## Frames

`ep.wrist_track("L")` and `ep.wrist_track("R", relative_to="camera")` return the wrist centre in metres and a full orientation. The default uses `palm_world` when provided, or an anatomical proxy from wrist and index, middle and pinky bases. Local +Y points along the middle ray, +Z out of the palm and +X is their cross product. An authored frame takes its convention from the producer. A wrist frame describes neither a forearm joint nor a robot tool centre.

`axes="mano"` selects the MANO root rotation with the same wrist origin. A MANO translation parameter can differ from the wrist centre. Use the corrected translation and shape when replaying the final motion. Respect the per-side shapedirs convention in `scene["human"]`.

- MANO arrays in `motion.npz` have leading dimensions [frames, 2]. `mano_rotmat` ends in [16,3,3] for root and 15 local rotations. `mano_betas` ends in [10], `mano_transl` in [3], world `J` in [21,3] and world `V` in [778,3]. `faces` has shape [2,1538,3]. The final rest convention uses flat hands. For valid MANO frames `ep.hand("R", f)` exposes the parameters, world joints and skin without loading the model.
- For native Blender hands the animation lives in the project. Optional `J` or `palm_world[N,2,4,4]` supplies a wrist, with `palm_valid` if needed. A native mesh alone may have no computable wrist. Use the reported source and validity. Missing or ambiguous observations must not become zero-valued poses.
- `wrist.dynamics(T,valid,t_ns)` measures velocities on the actual clock. Check wrist speed and palm turns around releases and reappearances. Preserve real fast motion.

## Seeds

Use the [setup guide](../../../../docs/setup.md#hand-expert) for resources. For known intrinsics pass `--intrinsics FX FY CX CY`. The estimate without calibration can be depth-biased. `--clock` takes an aligned int64 nanosecond NPY. `--cameras` instead supplies K and metric OpenCV camera-to-world C or T_world_cam plus matching t_ns in an NPZ. For irregular time supply the clock too. This route uses your camera trajectory.

```sh
python -m ego3r.studio.fah_video INPUT.mp4 seed.npz --model fah --parameters
```

The FAH adapter uses one row per detection. `t` is zero-based and `h` uses R=0, L=1. `frame_ptr` preserves empty frames and multiple detections. Establish identity before fitting. `fit_valid` means the captured parameters reproduce the camera mesh within the adapter check. It says nothing about physical correctness. A filled or zero-score row is weak evidence. The palm and five finger probabilities in `contact_fingers` do not identify an object.

The normal observation path keeps tip post-processing. The parameter path disables off-manifold tip extension and captures the optimizer state, cold-starting each mesh fit while retaining video tracking. Parameter capture depends on FAH internals. Count valid rows. Missing or ambiguous states can still leave useful image observations. Save seeds separately from the final Episode.

For trusted rows, `fit_rotmat_cam`, `fit_betas`, `fit_transl_cam` and `fit_wrist_cam` describe the hand in the camera frame. For a supplied camera, `fit_root_world` and `fit_wrist_world` provide placed values. Re-estimate the final translation when changing wrist targets. `mano.HandModel` and `wrist_fit.WristFit` can help. Inspect signatures and units, since some solvers use mm internally.

## Compare

For a MANO candidate and a single identified person with identical video, crop, clock and intrinsics, compare changes against the saved seed. These differences flag review locations without declaring either estimate correct.

```python
import numpy as np
from ego3r.studio.delivery import load
ep = load("RESULT")
z = dict(np.load("seed.npz", allow_pickle=False))
assert np.array_equal(ep.motion["t_ns"], z["t_ns"]) and np.allclose(ep.motion["K"], z["K"])
for h, side in enumerate("RL"):
    a = ep.wrist_track(side, relative_to="camera", axes="mano")
    t = z["t"]
    count = np.bincount(t[z["h"] == h], minlength=ep.n)
    ok = (z["h"] == h) & (count[t] == 1) & z["fit_valid"] & z["positive_score"] & ~z["zero_score_or_fill"] & a["valid"][t]
    i = t[ok]
    if not i.size:
        continue
    A = a["T"][i]
    shift = (A[:, :3, 3] - z["fit_wrist_cam"][ok]) * 1000
    cos = ((A[:, :3, :3] * z["fit_rotmat_cam"][ok, 0]).sum((1, 2)) - 1) / 2
    deg = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    for key, value in [("wrist_mm", np.linalg.norm(shift, axis=1)), ("root_deg", deg)]:
        print(side, key, "n", len(i), "median", round(float(np.median(value)), 2), "review_frames", (i[np.argsort(-value)[:3]] + 1).tolist())
```
