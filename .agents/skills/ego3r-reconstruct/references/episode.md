# Episode v1

A directory with schema `ego3r.episode/1` is the exchange unit. The reader works independently of the solver, the original footage and model weights. Extract the directory first and keep filenames unchanged.

| File | What to use it for |
|---|---|
| `scene.blend` | Editable roots, geometry, animation and camera. Object IDs resolve through the scene manifest. |
| `scene.json` | Source identity, coordinates, scale provenance, camera, human representation, object hierarchy, pose fields and contact channel descriptions. |
| `motion.npz` | Numeric and string arrays, loaded with pickle disabled. Time, hand availability, camera, object tracks and any active surface witnesses. |
| `task.json` | Title, description, phases, interactions, goal verdict and any task checks. |
| `quality.json` | File digests, creation state, recorded limitations and other producer evidence. |
| `preview.mp4` | Quick playback. Use the arrays for metric timing. |

## Read

Run the following in the repository root after installation. Substitute any delivered path and its object ID. Use `list(ep.objects)` to find available IDs.

```python
import numpy as np
from ego3r.studio import delivery, bundle

folder = "examples/push"
ep = delivery.load(folder)
m = ep.motion
f = 18
i = ep.index(f)
print(ep.task["title"], ep.phase_at(f), ep.task["interactions"])
print(m["t_ns"][i], m["source_wh"], m["C"][i], m["K"][i])
print({k: v["root"] for k, v in ep.objects.items()})

slider, available = ep.track("slider")
in_camera, camera_valid = ep.track("slider", relative_to="camera")
wr = ep.wrist_track("R", relative_to="slider")
world = ep.wrist_track("R")
ok = wr["valid"] & world["valid"] & available
np.testing.assert_allclose(slider[ok] @ wr["T"][ok], world["T"][ok], atol=1e-6)
print("Object-relative wrist in metres", wr["T"][ok, :3, 3])
print("Source of wrist frame", wr["source"])
for side in ("L", "R"):
    hand = ep.hand(side, f)
    print(side, None if hand is None else sorted(hand))
print(list(ep.contacts(f)))
print(bundle.review_status(folder)["status"])
```

- API frames and Blender frames start at 1. Phases include both endpoints. NumPy indexing starts at 0. `ep.frame_at(t_ns)` returns the nearest in-range frame. Use integer nanoseconds for time differences. A supplied acquisition clock may differ from nominal frame rate.
- Matrices act on column points. Positions are metres. `C[i]` maps OpenCV camera coordinates (+X right, +Y down, +Z forward) to world. `K[i]` uses pixels at `source_wh`. For a Blender camera transform use `C[i] @ diag(1,-1,-1,1)`. Inspect `coordinates` for world axes and `scale` for how metric scale was obtained.
- `ep.track(id)` returns `(T, valid)` with shape `[N,4,4]` and `[N]`. The local-to-reference transform is `inv(T_world_ref) @ T_world_object`. Supply `relative_to="camera"` or an object ID. For an object named camera or world use `("object", id)`. The wrist API returns a dictionary with the same transform direction. Read the validity mask before using values. A transform can be known outside the view.
- Read hand order from `scene["human"]["order"]`. Invalid hand frames return `None`. `shown` controls rendering. The optional `inference_flag`, `scores` and `observations` describe separate aspects of provenance. Empty means unreported. [Wrist conventions and MANO examples](wrist.md).
- `ep.contacts(f)` yields positive annotations with hand, region, object ID, part, local and world points, vertex, distance in mm and available triangle data. Respect each channel's interpretation and radius. Unannotated frames may be unknown. Proximity cannot establish force.
- `ep.task["goal"]["verdict"]` can be `pass`, `fail`, `unknown` or `unscored`. Read checks and limitations before interpreting a successful replay.

## Write

Use `delivery.mano_episode` or `delivery.blender_episode`, then `delivery.save(dest, ep, blend=path, preview=movie)` into a fresh directory. The [complete synthetic builder](../../../../examples/make_push.py) illustrates the native path. Change the input reference to your original permitted source for a reconstruction. Supply your own camera calibration, estimated geometry and timing. A new candidate starts unreviewed.

- Use `t_ns[N]` as int64, `source_wh[2]`, `C[N,4,4]`, `K[N,3,3]`, `hands[2]` and boolean `valid[N,2]`. Keep original source time. The uniform Blender replay check requires absolute time deviation below 2 ms after subtracting the first timestamp. If your source is irregular, explicitly document a resampled working clock and its source mapping or report the mismatch. Never silently substitute a nominal clock.
- Assign each independently useful object a stable ID and Blender root. For instance, `dict(id="drawer", root="Panel", parent="cabinet", pose=delivery.pose_fields("slide"))` references `slide_R[N,3,3]` and `slide_T[N,3]`. These are world poses, including any parent motion. Static roots use `static=True` and unbatched rotation and translation. Bake scale into geometry. A parent field describes a relation. Inspect the actual Blender hierarchy before relying on inherited motion.
- Each task needs title, description and contiguous `phases` with `start`, `end` and `description` covering the whole clip. Each interaction names `object_ids`, `hand` (R, L or null), its inclusive interval and description. Tie task-specific checks to observable changes. Use explicit unknowns when evidence is insufficient.
- Camera and hand mesh names must match the saved file. Native contact annotations require a consistent evaluated skin cache. The MANO layout is described in the [wrist reference](wrist.md#frames). `python -m ego3r.studio api delivery.Episode.validate --source` shows the exact invariants.

## Review

`inspect RESULT` checks structure, consistency and attached evidence. `inspect RESULT --blend` also opens the saved file, compares all integer frames and tests a small root edit on a temporary copy. This checks file compatibility. It does not watch the motion or certify a grasp.

| Status | Meaning |
|---|---|
| `no_attached_review` | A bare candidate, possibly with ordinary notes. No verified attached review. |
| `unverified_legacy_review` | An older assessment exists without the portable evidence chain. |
| `reviewed` | The attached review, decision, file digests and archived replay agree. Read the intended use and limitations. |

A broken attached review raises an error. `quality.json` retains the creation state even after a reviewed package is made. `delivery.load` validates the core. Call `bundle.review_status` to verify the attachment as well. Neither authenticates the reviewer. [How to retain actual observations and package a review](workspace.md#evidence).

## Editing

Work on a copy. To locate a mesh in Blender, open the file and look up the root name in `bpy.context.scene.objects`. Include its mesh children up to the next independent root. For modified geometry use `evaluated_get(depsgraph)`, `to_mesh()` and `to_mesh_clear()`. Apply the evaluated world matrix before comparing surface locations. Run the following outside Blender for rigid tracks.

```python
from ego3r.studio.blend_tracks import read_rigid
tracks, fps, parents = read_rigid("examples/push/scene.blend", ["Slider", "Rail"])
print(tracks["Slider"][-1], fps, parents)
```

Export a fresh candidate after edits. Refresh affected trajectories, skins, contact witnesses, goal checks, preview and review. `skin_contacts.capture` can resample stable rigid surfaces with named skin regions. Native rigs need explicit vertex groups. Changing the topology invalidates old triangle IDs. Rigid readback alone cannot update deformations or certify contact.

