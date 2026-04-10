#!/bin/bash
# Inventory datasets for this project.
# Per project rules, this script does not download anything until the gate is opened.
set -euo pipefail

SHARED="${DATASET_DIR:-/Volumes/AIFlowDev/RobotFlowLabs/datasets}"

echo "Checking shared volume at ${SHARED}..."
if [ ! -d "${SHARED}" ]; then
    echo "WARNING: Shared volume not mounted at ${SHARED}"
    echo "Mount the external drive first, or set DATASET_DIR env var"
    exit 1
fi

check_dataset() {
    local name="$1"
    local pattern="$2"
    echo
    echo "[${name}]"
    find "${SHARED}" -maxdepth 2 -iname "${pattern}" | sort || true
}

check_dataset "visdrone" "*visdrone*"
check_dataset "uavdt" "*uavdt*"
check_dataset "dronevehicle" "*dronevehicle*"
check_dataset "seadronessee" "*seadronessee*"
check_dataset "mega-uav" "*mega*uav*"

echo
echo "Inventory complete. No downloads were started."
