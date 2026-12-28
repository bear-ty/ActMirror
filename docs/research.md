# Research configuration

ActMirror gives the agent a skill, shared tools, a programming environment and an Episode interface. The agent chooses how to model and solve each video. The recommended instruction asks it to preserve credible wrist, palm and finger estimates while fitting the scene, and to revise them when the video or the geometry indicates an error.

## What the paper measures

- **Hand placement.** On ten HOT3D clips, ActMirror and FAH-L covered all 2,516 eligible hand frames. Mean camera-space joint error was 18.27 mm for ActMirror and 21.38 mm for FAH-L. FAH-L retained lower wrist-relative error. See [Table 2](https://bear-ty.github.io/ActMirror_page/files/paper.pdf#page=6).
- **Guidance and revision.** We ran the same harness with the original instruction and with one added paragraph on hand priority. We inspected the original results, piloted three clips, studied a selected handoff and fixed the wording for six more clips. We scored one completed run per clip and condition. In pooled hand frames, the two instructions corrected 87 and 88 of 99 FAH-L wrist depth errors over 50 mm. Of the other 2,417 hand frames, 304 and five crossed that threshold, respectively. The tables weight clips equally. See [Table 3](https://bear-ty.github.io/ActMirror_page/files/paper.pdf#page=6) and the [breakdown](https://bear-ty.github.io/ActMirror_page/files/paper.pdf#page=16).
- **Resource comparison.** Under the original instruction, four paired runs varied domain guidance, solvers and diagnostics together. Both conditions retained programming, Blender, the hand expert and the Episode interface. With these resources, clips with intersections at recorded frames fell from two to zero, while camera-space joint error rose on all four. Check hand fidelity and mesh clearance separately. See [Table S2](https://bear-ty.github.io/ActMirror_page/files/paper.pdf#page=12).
- **Reuse.** Three longer H2O demonstrations follow capsule handling across rooms. The robot examples reuse reconstructed paths in MuJoCo with separately configured collision shapes, masses and controllers. The paper distinguishes trained policies from programmed controllers in [Section 5](https://bear-ty.github.io/ActMirror_page/files/paper.pdf#page=8).

## Using the release

The command defaults to FAH-L. The paper used standard FAH-L for hand comparisons and made its replayable MANO fit available to the agent for initialization. They differ in fingertip handling. The Skill includes practical guidance on cropped wrists and contact checks derived from the study. Individual runs can follow different solutions. The release includes a synthetic example. Obtain any licensed models and research videos separately.
