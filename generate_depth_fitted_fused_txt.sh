#!/bin/sh
for dir in mask depth_fitted_fused; do
    [ -d "$dir" ] || continue
    find "$dir" -maxdepth 1 -type f -name '*.png' -printf '%f\n' | LC_ALL=C sort -n | awk -v dir="$dir" '{name=$0; sub(/\.png$/, ""); print $0, dir "/" name}' > "$dir.txt"
done
