"""Place four single-click launchers beside an already-staged desktop application."""

import argparse
from pathlib import Path


def create(target, directory):
    mac = target == "mac"
    command = (
        "./Loxi Singer Studio.app/Contents/MacOS/Loxi Singer Studio"
        if mac
        else "./Loxi-Singer-Studio"
    )
    for letter in "ABCD":
        launcher = directory / ("Preview-" + letter + (".command" if mac else ".sh"))
        launcher.write_text(
            '#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nexec "'
            + command
            + '" --design '
            + letter
            + ' "$@"\n'
        )
        launcher.chmod(0o755)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=["mac", "linux"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    create(args.target, args.directory)
