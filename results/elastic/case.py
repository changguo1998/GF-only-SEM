"""Run the compact layered model through the shared half-space setup."""

import sys
from pathlib import Path

from results.boundary.case import extract, prepare

name = sys.argv[2]
model, *numbers = name.split("-")
if model != "strata":
    raise ValueError(name)
if sys.argv[1] == "prepare":
    prepare(model, *map(int, numbers))
else:
    extract(name, destination=Path(__file__).resolve().parent)
