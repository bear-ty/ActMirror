# Workspace and review evidence

## Work locally

The recorder is optional. Use a new JOB outside the source directory. Keep paths consistent across commands. The active agent decides how to solve the clip. A terminal, the Python API and direct Blender scripts are equally useful.

```sh
python -m ego3r.studio open JOB INPUT.mp4 --goal "Reconstruct the operation and release"
python -m ego3r.studio status JOB
python -m ego3r.studio tools "optical flow" --guide
python -m ego3r.studio api delivery.save wrist_fit.WristFit
```

`open` fingerprints the input and creates folders for scratch work, tools, candidates, evidence and the record. Set `--seconds` and `--reserve` only if a time limit was agreed. One optional call for a script you have written is `python -m ego3r.studio run JOB -- python JOB/tools/fit.py`. It runs from the caller's working directory with `EGO_SOURCE`, `EGO_WORK` and `EGO_STUDIO_ROOT` set. Use a trusted program. The recorder cannot isolate arbitrary code or meter an external agent automatically.

Keep scripts and consequential choices together. `note JOB "reason" FILE` records a snapshot. `verify JOB` checks the source and saved records. `brief RESULT --job JOB` reopens the current phase and risk index. Use `api path/to/fit.py:solve --source` to inspect one function. If context is short, save the best file paths, rejected assumptions, remaining evidence gaps and next decision in the job. Skip background reading that will not change the solution.

## Evidence

Store the first playable candidate and meaningful changes separately. Review the actual files that will be delivered. For example, use the project's real camera names in `blender -b --factory-startup -Y --python-exit-code 12 -P ego3r/studio/blend_views.py -- RESULT/scene.blend NEW_DIR Camera,Side 50 saved 1 20`. Omit the final frame list for a full render. `view_grid.render` and `view_grid.encode` can make synchronized BGR previews.

The portable review format is an option for sharing verified results. The six-file Episode alone is sufficient for reading. When using the recorder, these commands help identify missing evidence.

```sh
python -m ego3r.studio.measurement JOB RESULT --rate 2
python -m ego3r.studio audit JOB RESULT
python -m ego3r.studio brief RESULT --job JOB
```

The mesh pass samples frames and intervening times on the actual saved geometry. Check unscanned objects, part identity and the scan's assumptions. The generic six-region hand scan needs a supported mesh or explicitly validated vertex regions. For new topology supply your own evidence, retain gaps and report any limits of the generic gate. Never force a status by describing an unexamined case as clear.

For a review attachment, use `brief.snapshot(delivery.load("RESULT"))` for the exact source, task, frame and video binding. In `JOB/evidence` keep the four JSON records below tied to that candidate. The synthetic unit fixture in [test_bundle.py](../../../../ego3r/studio/test_bundle.py) illustrates field shapes. Its mock checks cannot support a real decision.

- `global.json` contains full scan results and task checks. Measurement keeps an existing file. Archive stale evidence and recompute against the new candidate.
- `views.json` names views, source and primary camera, plus observations with one-based frames, views, finding and recheck flag. Link the reviewed media by filename and hash or a relative evidence image path and SHA256. Record frames you actually inspected. Keep programmatic coverage separate.
- `interaction.json` records a verdict, unresolved problems, visual evidence and measured holds or task-specific alternative evidence. Establish what supports each active object and check changes at release.
- `review.json` records the decision, rationale, before and after, full episode review, risks, repair windows and rechecks, limitations and unresolved issues. Document genuinely unchanged candidates. Distinguish a plausible single-view inference from a known failure.

Review status is in the JSON. A successful command can still report `repair_required`. Address actionable failures, then revisit both transitions and the full clip. For a reviewed candidate use `python -m ego3r.studio pack JOB RESULT reviewed.zip --use "editable kinematic replay"`. Keep its guide and review folder together. The optional `seal` command records a local snapshot. It does not create the portable review.

