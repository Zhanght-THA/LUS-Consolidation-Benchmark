#!/usr/bin/env python3
"""Automatic environment reconstruction is retired; use manual family setup."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    print('No packages were installed or changed.')
    print('Create separate model-family environments following: ' + str(ROOT / 'configs/software_environments.json'))
    print('Map existing Python executables in configs/runtime.local.json.')
    print('Install the selected profile with python tools/install_profile.py PROFILE.')
    print('Run tools/run_release_checks.py with --runtime-config after installation.')
    # Stop legacy automatic launchers before they use a partially built environment.
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
