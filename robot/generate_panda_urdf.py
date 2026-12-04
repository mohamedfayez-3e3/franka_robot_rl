"""Generate a standalone local-mesh Panda URDF from Franka's supplied Xacro."""
from __future__ import annotations
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION = ROOT / "robot" / "franka_description"
SOURCE = DESCRIPTION / "robots" / "panda" / "panda.urdf.xacro"
OUTPUT = ROOT / "robot" / "generated_urdf" / "panda.urdf"

def main() -> int:
    executable = shutil.which("xacro")
    if executable is None:
        print("Xacro executable not found. Install in a ROS environment with:", file=sys.stderr)
        print("  sudo apt update && sudo apt install ros-${ROS_DISTRO}-xacro", file=sys.stderr)
        print("Then source the ROS setup file and ensure this package is in ROS_PACKAGE_PATH.", file=sys.stderr)
        return 2
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    package_path = str(ROOT / "robot")
    if env.get("ROS_PACKAGE_PATH"):
        package_path += os.pathsep + env["ROS_PACKAGE_PATH"]
    env["ROS_PACKAGE_PATH"] = package_path
    with tempfile.NamedTemporaryFile(suffix=".urdf", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        command = [executable, str(SOURCE), "hand:=true", "gazebo:=false"]
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            subprocess.run(command, check=True, env=env, stdout=stream)
        urdf = temporary.read_text(encoding="utf-8")
        def local_mesh(match: re.Match[str]) -> str:
            asset = match.group(1)
            source_asset = (DESCRIPTION / "meshes" / asset).resolve()
            if not source_asset.is_file():
                raise FileNotFoundError(f"Official mesh missing: {source_asset}")
            relative = os.path.relpath(source_asset, OUTPUT.parent.resolve()).replace(os.sep, "/")
            return f'filename="{relative}"'
        urdf, count = re.subn(r'filename="package://franka_description/meshes/([^"]+)"', local_mesh, urdf)
        if count == 0:
            raise RuntimeError("Xacro output contained no expected Franka mesh URIs.")
        if "package://" in urdf or "$(find" in urdf:
            raise RuntimeError("Unresolved package reference remains in Xacro output.")
        OUTPUT.write_text(urdf, encoding="utf-8", newline="\n")
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Generated: {OUTPUT}")
    print(f"Resolved official mesh references: {count}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
