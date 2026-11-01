# Run an autopose command in the GPU container, e.g.
#   .\docker\gpu.ps1 python -m autopose.gpu.search --all --hands right left
# Builds the image on first use. Docker's disk lives on F: (junctioned).
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$image = 'autopose-gpu:1'
if (-not (docker images -q $image)) { docker build -t $image (Join-Path $root 'docker') }
docker run --rm --gpus all `
    -v "${root}:/work" `
    -v "F:\fo4dev\personal_devtools\offset_maker:/offset_maker:ro" `
    -v "F:\fo4dev\personal_devtools\offset_maker\data\vanilla-grab-catalog:/catalog:ro" `
    $image @args
