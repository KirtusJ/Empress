#!/bin/sh
# Run from design/. ImageMagick 7.1.1-43 Q16.
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
here=$PWD
font=$(realpath "$1")
(cd "$tmp" && python3 "$here/render.py" "$font")
# Leave space above the eye while keeping the bill legible at 64 px.
magick -size 512x512 xc:none \
  \( "$tmp/mascot.png" -resize '508x419!' \) -geometry +2+96 -composite \
  \( crown.png -resize 162 \) -geometry +136+42 -composite -strip PNG32:mascot.png
magick mascot.png -resize 64 -strip PNG32:icon.png
for theme in light dark; do
  # Restore the linear ground under the old bird. Leave every letter intact.
  magick "$tmp/$theme.png" \( +clone -crop 440x360+0+0 +repage \
    -fx 'u.p{0,j}+(u.p{439,j}-u.p{0,j})*i/439' \) -geometry +0+0 -composite \
    \( mascot.png -resize 304 \) -geometry +134+28 -composite -strip "PNG24:$theme.png"
done
sha256sum dark.png icon.png light.png mascot.png crown.png > SHA256SUMS
