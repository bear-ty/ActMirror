# Choosing evidence

| Symptom | Useful challenge |
|---|---|
| Stable projected fingertips and implausible wrist depth | Inspect the wrist and palm separately, including the other hand. Propagate from both sides of the crop and compare with object depth and the forearm. |
| Two hands require incompatible scales | Inspect image resizing, lens distortion, timestamp offsets, rig convention and object dimensions. Verify the desk edge and which surfaces can actually support each item. |
| Good hand estimates only before occlusion | Keep the reliable intervals. Use shape continuity, local object anchors and reappearance to refit the missing interval, or replace the estimate entirely. |
| Contact looks good from the source view only | Inspect side and reverse playback, silhouette, finite contact area and relative motion. Re-evaluate whether grasp, slip or transfer best explains the action. |
| Better collision counts but weaker grasp | Compare the size and duration of the old overlap against the new gaps, palm rotation and lost support. Try a different surface or object hypothesis or keep the prior candidate. |
| Scene looks plausible but the operation is wrong | Check secondary props, identity through occlusion, temporal order, functional geometry, and where load or motion transfers. |

Record what evidence changed the decision. Distinguish an observation in the source from an inference or a view rendered from your own model. Several plausible solutions can project almost identically.

