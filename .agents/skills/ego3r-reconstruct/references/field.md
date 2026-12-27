# Field notes

Each example is a starting point. When the evidence contradicts a tool, revisit its assumptions or replace it. The [extended Chinese notes](field.zh.md) contain additional modelling and diagnostic examples.

## Image

Separate camera and object motion. Compare background tracks on several static regions at different depths. A homography can work for a desk and fail for a nearby hand. `planar.PlanarTracker` and `patch_flow.patch_motion` help test such hypotheses. Use original pixels for small hands. Carry crops, rotations and lens corrections through the projection model.

Compare projected edges, notches, labels and occlusion order across time. Disagreement limited to one surface often points to geometry or texture registration. A consistent scale change across objects can indicate a camera error. Use `printed_plane`, `surface_fusion` or `surface_transfer` for usable clean views. Mask hands, shadows and specular highlights. Infer hidden sides explicitly. A texture that swims is a reason to revisit shape or pose before repainting.

## Motion

Choose reliable moments around state changes. Propagate local anchors forward or backward only through phases that actually preserve them. Compare predicted points with optical flow. At a turn or regrasp, update correspondences. A rigid hand–object transform may erase sliding, finger exchange or release. For a tool with a load, inspect both the grip and the changing load footprint.

Inspect local finger rotations as well as the wrist path. Use `review.screen`, `rotation_motion` or a custom image residual to locate sudden changes. Retain fast rebounds present in the source. Check both boundaries of a local repair. Apply the same care to held objects and camera trajectories. When independent chunks are needed, preserve identity and coordinate transforms over the overlap.

## Surfaces

A vertex can lie outside while a triangle cuts through a thin wall. Inspect finite triangles, their edges and the side of contact. Use `triangle_box` or `triangle_cylinder` for appropriate solids. Open meshes and handles with holes need other representations. Test the inner aperture at the rim when a finger or moving part passes through. A solid envelope that helps exterior grasps may reject a valid insertion.

For hand self-contact, inspect skin folds and adjacent fingers through motion. `SkinNeighbours` can discourage non-local proximity but a seed already on the wrong side may require reopening the hand. Confirm hidden fingers and surface geometry from a new perspective. Compare both solutions against the source before accepting the cleaner separation.

## Function

A short distance to a handle can hide an unsupported load. Look at opposing regions, contact normals, available area, gravity direction and how motion continues when the other hand lets go. Check contact on the working face of a button, the path of a spout or the supported area of a tool. The mechanism can move without proving the intended external effect.

Use `near_runs`, `pad_contact` or `opposed_sheet` to examine changing support. For a moving part, `hinge_trace` or `plunger` can relate visible features to angular or linear travel. `support_bridge` can connect motion across a change of support. Use direct image evidence where available and retain uncertainty when a force or state cannot be determined.

