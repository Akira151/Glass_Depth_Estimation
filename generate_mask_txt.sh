#!/bin/sh
find mask -maxdepth 1 -type f -name '*.png' -printf '%f\n' | LC_ALL=C sort -n |
    awk '{name=$0; sub(/\.png$/, ""); print $0, "mask/" name}' > mask.txt
