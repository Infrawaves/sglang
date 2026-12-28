#!/usr/bin/env bash
set -euo pipefail

out=${1:-"startup-host-$(hostname)-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$out"
{
  echo "timestamp=$(date --iso-8601=seconds 2>/dev/null || date)"
  echo "hostname=$(hostname -f 2>/dev/null || hostname)"
  echo "kernel=$(uname -sr)"
  echo "arch=$(uname -m)"
  echo "cmdline=$(cat /proc/cmdline 2>/dev/null || true)"
  echo
  echo '=== CPU / NUMA ==='
  lscpu 2>&1 || true
  numactl --hardware 2>&1 || true
  echo
  echo '=== Memory ==='
  free -h 2>&1 || true
  grep -E 'MemTotal|MemAvailable|HugePages|Hugepagesize|Hugetlb' /proc/meminfo 2>/dev/null || true
  echo
  echo '=== HugeTLB / THP ==='
  for f in /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag; do
    [ ! -r "$f" ] || { printf '%s: ' "$f"; cat "$f"; }
  done
  for d in /sys/kernel/mm/hugepages/hugepages-*; do
    [ ! -d "$d" ] || { echo "--- $d"; cat "$d"/{nr_hugepages,free_hugepages} 2>/dev/null || true; }
  done
  echo
  echo '=== GPU / NIC ==='
  nvidia-smi -L 2>&1 || true
  nvidia-smi topo -m 2>&1 || true
  ibv_devices 2>&1 || true
  ibdev2netdev 2>&1 || true
  for d in /sys/class/infiniband/*; do
    [ -e "$d" ] || continue
    echo "--- $d"
    readlink -f "$d/device" 2>/dev/null || true
    cat "$d/device/numa_node" 2>/dev/null || true
  done
  echo
  echo '=== Mooncake-related environment (values redacted where likely sensitive) ==='
  env | grep -E '^(MC_|MOONCAKE_|SGLANG_.*(HICACHE|DISAGG|MOONCAKE))' | sed -E 's/(TOKEN|PASSWORD|SECRET|KEY)=.*/\1=<redacted>/I' | sort || true
} >"$out/host-topology.txt" 2>&1

echo "Saved $out/host-topology.txt"
