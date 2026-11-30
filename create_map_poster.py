#!/usr/bin/env python3
"""
City Map Poster Generator: runs the maptoposter command line (maptoposter.cli).

Usage:
  python create_map_poster.py --city <city> --country <country> [options]

Same switches, output and exit status as the maptoposter command and
python -m maptoposter; maptoposter/cli.py documents them.
"""

from maptoposter.cli import main

if __name__ == "__main__":
    main()
