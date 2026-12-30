# Start a reconstruction

Follow the [reconstruction setup](README.md#reconstruction-setup) and activate the environment in the shell your agent will use. Keep the full checkout, including `.agents`. Use a fresh multimodal coding session in its root with access to your video, a writable output parent, a working Python environment and Blender. Configure only the [experts you intend to use](docs/setup.md). In the shell the agent will use, run `python -m ego3r.studio doctor`. Check that the interpreter and package point to this installation.

## Paste into your agent

Replace the two paths, including the angle brackets. Use absolute paths, with a **new** output directory. Give the agent the path to your environment if it does not inherit the shell.

```text
Use ActMirror. Read .agents/skills/ego3r-reconstruct/SKILL.md in this checkout.
Input video (read-only)  <absolute video path>
New job directory       <absolute output path>

Reconstruct the complete manipulation in an editable Blender scene.
Keep the camera, hands, independently editable objects, support surfaces,
important moving parts and task stages on one clock. Preserve credible
wrist, palm and finger observations from the first scene estimate.
Use object and image evidence to correct unreliable hands when needed.

Choose your own tools and approach. You may write and run new programs,
build geometry and replace the solver. Keep the first playable candidate.
Review the saved motion against the source and from another angle, repair
important failures and recheck the result. Leave code and evidence in
the job. Put the best six-file Episode in RESULT under the job directory.
Report how to open it, what you checked and any uncertainty or failures.
Keep all work local to the approved environment. Ask before using paid
services, downloading restricted assets or sending footage elsewhere.
```

The CLI provides local tools. The active agent supplies perception, decisions, code and review. Opening a workspace alone does not launch a model. If the client hides dot directories, point it to the full Skill path explicitly. Give it permission to view images and run trusted programs in the workspace.

You can add calibration, scale references, a time limit, a desired rig or a priority in plain language. For example, *I need MANO for imitation. Keep the observed timing and report any uncertain wrist depth.* If MANO is unavailable, decide whether native animation suits your use.

## Inspect the result

Replace `RESULT` with the resulting Episode directory.

```sh
python -m ego3r.studio inspect RESULT
python -m ego3r.studio inspect RESULT --blend
python -m ego3r.studio.read_episode RESULT --wrist R --reference camera
```

Watch `preview.mp4`, then open `scene.blend` and inspect the grasp, support and release from a new angle. Check the [meaning of the review status](.agents/skills/ego3r-reconstruct/references/episode.md#review) before reusing the output. A job may return a useful partial candidate. Preserve its limitations.

