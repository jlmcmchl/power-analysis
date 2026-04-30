import argparse
import os
import platform
import subprocess
import sys
import time
from typing import List, Tuple

parser = argparse.ArgumentParser(description="Convert hoot logs to wpilog format.")
parser.add_argument("folder", help="Folder containing hoot files to process")
parser.add_argument(
    "--override",
    action="store_true",
    help="Re-generate wpilog even when one already exists from the hoot log",
)
args = parser.parse_args()

tools_dir = os.path.dirname(os.path.abspath(__file__))
if platform.system() == "Windows":
    owlet_bin = os.path.join(tools_dir, "owlet-windows.exe")
else:
    owlet_bin = os.path.join(tools_dir, "owlet-macos")

hoots_dir = os.path.abspath(os.path.expanduser(args.folder))
if not os.path.isdir(hoots_dir):
    print(f"Folder does not exist or is not a directory: {args.folder!r}")
    sys.exit(1)


def is_hoot_file(path: str) -> bool:
    """Return True when path looks like a hoot log file."""
    name = os.path.basename(path).lower()
    return ".hoot" in name and not name.endswith(".wpilog")


def get_tasks(hoots_dir: str, override: bool = False) -> List[Tuple[str, str]]:
    """Return list of (input_path, output_path) to process."""
    result = []
    try:
        dest_files = set(os.listdir(hoots_dir))
    except NotADirectoryError:
        return []
    for entry in sorted(os.listdir(hoots_dir)):
        inp = os.path.join(hoots_dir, entry)
        if not os.path.isfile(inp):
            continue
        if not is_hoot_file(inp):
            continue
        if not override and f"{entry}.wpilog" in dest_files:
            continue
        result.append((inp, os.path.join(hoots_dir, f"{entry}.wpilog")))
    return result


tasks: List[subprocess.Popen] = []
for inp, out in get_tasks(hoots_dir, override=args.override):
    tasks.append(subprocess.Popen([owlet_bin, inp, out, "-f", "wpilog"]))

if not tasks:
    print(f"No hoot files found to process in: {hoots_dir}")
    sys.exit(0)

while True:
    if all(task.poll() is not None for task in tasks):
        print("finished!")
        break

    time.sleep(1)
