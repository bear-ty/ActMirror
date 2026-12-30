"""Build an isolated ActMirror environment and validate the selected tools."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import venv

ROOT = Path(__file__).resolve().parents[1]
FAH = "git+https://github.com/noahcao/FAH.git@4c0902aab99edc3d2d20f0faa95b255783dd3913"
WINDOWS = os.name == "nt"


def activation(folder, paths):
    if WINDOWS:
        def quote(value):
            return "'" + str(value).replace("'", "''") + "'"
        lines = [". " + quote(folder / "Scripts" / "Activate.ps1")]
        lines.extend(f"$env:{name} = {quote(value)}" for name, value in paths.items())
        target = folder / "activate-actmirror.ps1"
        command = ". " + quote(target)
    else:
        lines = [". " + shlex.quote(str(folder / "bin" / "activate"))]
        lines.extend(f"export {k}={shlex.quote(str(v))}" for k, v in paths.items())
        target = folder / "activate-actmirror.sh"
        command = ". " + shlex.quote(str(target))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8-sig" if WINDOWS else "utf-8")
    print(f"\nActivate in each new shell with\n{command}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="private folder with fah-weights/, sam3d/ and mano/")
    parser.add_argument("--blender", default=os.getenv("EGO_BLENDER") or "blender")
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv-actmirror")
    parser.add_argument("--fah-source", type=Path, help="use a trusted local FAH checkout")
    parser.add_argument("--mano-models", type=Path,
                        help="convert trusted original MANO v1.2 pickles into a new private mano/ folder")
    parser.add_argument("--torch", choices=("cu128", "cu126", "cu130", "cpu"), default="cu128")
    parser.add_argument("--vision-only", action="store_true", help="skip Blender, PyTorch and FAH")
    parser.add_argument("--defer-assets", action="store_true", help="install before provisioning private files")
    args = parser.parse_args()
    if args.vision_only and (args.defer_assets or args.assets or args.fah_source or args.mano_models):
        parser.error("Use --vision-only on its own, without hand expert options.")
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        parser.error("Run this installer with Python 3.11 or 3.12.")
    folder = args.venv.expanduser().resolve()
    py = folder / ("Scripts/python.exe" if WINDOWS else "bin/python")
    marker = folder / "actmirror-install.txt"
    profile = f"{ROOT}\n{sys.version_info.major}.{sys.version_info.minor}\n"
    profile += "vision" if args.vision_only else args.torch
    if folder.exists() and (not folder.is_dir() or (any(folder.iterdir()) and
            (not marker.is_file() or marker.read_text(encoding="utf-8") != profile))):
        parser.error("Use --venv with a new, empty directory for this checkout and profile.")
    paths = {}
    needed = []
    if not args.vision_only:
        if args.assets is None:
            parser.error("Pass --assets PATH or use --vision-only. See docs/setup.md.")
        blender = shutil.which(str(Path(args.blender).expanduser()))
        if not blender:
            parser.error("Set --blender to the Blender executable or put blender on PATH.")
        if args.fah_source and not (args.fah_source / "pyproject.toml").is_file():
            parser.error("Expected --fah-source to point to the FAH repository root.")
        if not args.fah_source and not shutil.which("git"):
            parser.error("Install Git or supply --fah-source PATH.")
        root = args.assets.expanduser().resolve()
        paths = {"EGO_BLENDER": str(Path(blender).absolute()), "EGO_FAH": str(root / "fah-weights"),
                 "EGO_SAM3D": str(root / "sam3d"), "EGO_MANO": str(root / "mano")}
        # Reuse the offline inventory before spending time installing large wheels.
        sys.path.insert(0, str(ROOT))
        os.environ.update(paths)
        from ego3r.studio.environment import doctor
        missing = doctor()["optional_missing_files"]
        mano = root / "mano"
        if args.mano_models:
            if mano.exists() or mano.is_symlink():
                parser.error("Will not overwrite mano/. Use a fresh asset directory or omit --mano-models.")
            source = args.mano_models.expanduser().resolve()
            if not all((source / name).is_file() for name in ("MANO_LEFT.pkl", "MANO_RIGHT.pkl")):
                parser.error("Expected MANO_LEFT.pkl and MANO_RIGHT.pkl in --mano-models.")
        elif not missing["EGO_MANO"]:
            # Check the original v1.2 marker without deserializing either file.
            for side in ("LEFT", "RIGHT"):
                if b"chumpy." in (mano / f"MANO_{side}.pkl").read_bytes():
                    parser.error("Legacy MANO files detected. Convert trusted originals with "
                                 "python -m bench.convert_mano SOURCE NEW_DIR (see docs/setup.md).")
        keys = ["EGO_FAH", "EGO_SAM3D"] + ([] if args.mano_models else ["EGO_MANO"])
        needed = [str(Path(paths[key]) / f) for key in keys for f in missing[key]]
        if needed and not args.defer_assets:
            parser.error("Missing private assets. See docs/setup.md#hand-expert\n" + "\n".join(needed))
    folder.mkdir(exist_ok=True, parents=True)
    marker.write_text(profile, encoding="utf-8")
    if not py.exists() or not (folder / "pyvenv.cfg").exists():
        venv.create(folder, with_pip=True)

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"

    def run(*arguments):
        subprocess.run([str(py), *map(str, arguments)], cwd=ROOT, env=env, check=True)

    install = ("-m", "pip", "install", "-c", ROOT / "constraints.txt")
    if not args.vision_only:
        # Select the wheel backend first. Resolve all runtime dependencies from PyPI below.
        run(*install, "--no-deps", "--index-url", "https://download.pytorch.org/whl/" + args.torch,
            f"torch==2.10.0+{args.torch}", f"torchvision==0.25.0+{args.torch}")
    expert = [] if args.vision_only else [args.fah_source.resolve() if args.fah_source else FAH, "torch", "torchvision"]
    run(*install, "-e", ".[vision]", *expert)
    run("-m", "pip", "check")
    run("-c", "import scipy, cv2, av; av.codec.Codec('libx264', 'w')")
    run("examples/read_push.py")
    if not args.vision_only:
        run("-c", "import torch, torchvision, smplx, fah; from fah.estimator import default_cam_int")
        if args.torch != "cpu":
            run("-c", "import torch; torch.zeros(1, device='cuda')")
        run("-m", "ego3r.studio", "inspect", "examples/push", "--blend")
        if args.mano_models:
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as scratch:
                converted = Path(scratch) / "converted"
                run("-m", "bench.convert_mano", source, converted)
                converted.rename(mano)
    if not args.vision_only and needed:
        print("Environment installed. FAH-L still needs these files:", *needed, sep="\n")
    activation(folder, paths)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Setup failed at {exc.cmd}. Check the error above and retry the same command.") from None
