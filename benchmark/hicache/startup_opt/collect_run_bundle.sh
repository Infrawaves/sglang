#!/usr/bin/env bash
set -euo pipefail

# Run once per node before/after experiments. Does not change system settings.
out=${1:-"startup-host-$(hostname)-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$out"
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
"$script_dir/collect_host_topology.sh" "$out"

if [[ $# -ge 2 ]]; then
  log=$2
  [[ -r "$log" ]] || { echo "Unreadable log: $log" >&2; exit 2; }
  cp -- "$log" "$out/server.log"
  grep -E 'startup-timing.*(mlock|host|mooncake_batch_register)|batch_register|mlock' "$log" >"$out/startup-timing-lines.txt" || true
fi

cat >"$out/README.txt" <<'EOF'
Collection bundle. Preserve this directory unchanged and attach it to the experiment record.
Host topology is observational only; no sysctl, hugepage, NUMA, NIC or service settings were changed.
Add the exact image, model, parallelism, cache state, run label and start/end timestamps to experiment-notes.txt.
EOF
cat >"$out/experiment-notes.txt" <<'EOF'
Run label:
Date/time and timezone:
GPU model/count:
Host architecture (x86_64/aarch64):
Image digest:
Model:
TP/EP/DCP/PP:
CPU/NUMA binding:
NIC selection/protocol:
Cache state (cold/warm):
Experiment arm and exactly one changed variable:
Start/end wall time:
Failure/cleanup observations:
EOF

echo "Bundle ready: $out"
