"""Exercise both pipeline stages with in-memory logs. No device or Seed access."""

import importlib.util
import io
import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = load_module("seed_pp2", "python/sglang/srt/seed_pp2.py")
report = load_module("k31_seed_report", "test/manual/k31_seed_report.py")
compare, collect = report.compare, report.collect


def fake(mode="control", page=4096):
    stages = []
    for pp in (0, 1):
        log = []
        for tp in range(8):
            rank = 8 * pp + tp
            prefix = f"[2026-01-01 00:00:00 PP{pp} ATTN_CP{tp} TP{tp} EP{tp}] "
            messages = [
                f"[startup-timing] seed_pp2 rank={rank} pp={pp} tp={tp} planned_pools={int(mode == 'planned')}",
                f"[seed-pp2] target_loaded rank={rank} protocol=rdma elapsed=2.7",
                f"[seed-pp2] host rank={rank} bytes={4096 * (pp + 1) + tp} allocator={'MooncakeHostTensorAllocator' if mode == 'control' else 'HostTensorAllocator'} mapping={'mooncake_native' if mode == 'control' else 'private_anon'} alloc_s=1 pin_s=2 locked=1",
                f"[startup-timing] seed_pp2_scheduler_ready rank={rank} tokens=250 elapsed=93.1s",
            ]
            if mode == "planned":
                size = 4096 * (pp + 1) + tp
                messages.append(
                    f"[startup-timing] hicache_prefault_take bytes={-(-size // page) * page} page_size_bytes={page} wait_s=0"
                )
            if mode == "control":
                messages.append(
                    f"[seed-pp2] pd_sync pp={pp} tp={tp} regions=105 elapsed=10"
                )
            else:
                messages.append(
                    f"[startup-timing] mooncake_prereg_summary tp_rank={tp} gpu_regions=95 remaining=10 gpu_s=2 join_s=0.1 remaining_s=20 before_pin_wait_s=0.75 before_capture_wait_s=0 overlap_s=1.25"
                )
            log.extend(prefix + s + "\n" for s in messages)
        if not pp:
            log.append("The server is fired up and ready to roll!\n")
        stages.append("".join(log))
    return stages


def read(logs, mode="control"):
    return collect([io.StringIO(text) for text in logs], mode)


class SeedTest(unittest.TestCase):
    def setUp(self):
        self.model = NS(
            load_format="remote_instance",
            remote_instance_weight_loader_backend="transfer_engine",
            remote_instance_weight_loader_seed_instance_ip="seed.test",
            remote_instance_weight_loader_seed_instance_service_port=31000,
            is_startup_weight_load_overlap=False,
            remote_instance_weight_loader_start_seed_via_transfer_engine=False,
        )
        self.disagg = NS(
            disaggregation_mode="prefill", disaggregation_transfer_backend="mooncake"
        )
        self.parallel = NS(
            nnodes=2,
            tp_size=8,
            pp_size=2,
            moe_ep_size=8,
            attn_dcp_size=8,
            node_rank=0,
            pp_rank=0,
            tp_rank=0,
        )

    def validate(self, cap=(10, 0)):
        return mod.validate_reader(self.model, self.parallel, self.disagg, cap)

    def test_rank_layout(self):
        control = read(fake())
        plans = json.dumps({str(r["rank"]): r["sizes"] for r in control["ranks"]})
        for rank in range(16):
            p = self.parallel
            p.node_rank = p.pp_rank = rank // 8
            p.tp_rank = rank % 8
            self.assertEqual(self.validate(), rank)
            self.assertEqual(
                mod.rank_plan(plans, rank), (4096 * (1 + rank // 8) + rank % 8,)
            )
        self.assertEqual(mod.rank_plan("", 7), ())

    def test_reject_incompatible(self):
        for obj, key, value in [
            (self.model, "load_format", "dummy"),
            (self.model, "remote_instance_weight_loader_backend", "nccl"),
            (self.model, "remote_instance_weight_loader_seed_instance_ip", None),
            (self.model, "is_startup_weight_load_overlap", True),
            (self.disagg, "disaggregation_mode", "decode"),
            (self.parallel, "pp_size", 1),
            (self.parallel, "moe_ep_size", 4),
            (self.parallel, "tp_rank", 8),
            (self.parallel, "node_rank", 1),
            (self.parallel, "nnodes", 1),
        ]:
            old = getattr(obj, key)
            setattr(obj, key, value)
            with self.assertRaises(ValueError):
                self.validate()
            setattr(obj, key, old)
        with self.assertRaises(ValueError):
            self.validate((10, 3))

    def test_dummy_requires_explicit_opt_in_and_no_seed(self):
        def validate():
            return mod.validate_reader(
                self.model, self.parallel, self.disagg, (10, 0), dummy=True
            )

        with self.assertRaises(ValueError):
            validate()
        self.model.load_format = "dummy"
        with self.assertRaises(ValueError):
            validate()
        self.model.remote_instance_weight_loader_seed_instance_ip = None
        self.assertEqual(validate(), 0)
        self.model.remote_instance_weight_loader_start_seed_via_transfer_engine = True
        with self.assertRaises(ValueError):
            validate()

    def test_invalid_plans(self):
        for bad in (
            [],
            {},
            {"1": [1024]},
            {str(i): [False] for i in range(16)},
            {str(i): [-1] for i in range(16)},
        ):
            with self.assertRaises(ValueError):
                mod.rank_plan(json.dumps(bad), 1)

    def test_all_modes(self):
        a = read(fake())
        for mode in ("candidate", "planned"):
            b = read(fake(mode), mode)
            compare(a, b)
            self.assertEqual(b["target_seed_ranks"], 16)
            row = b["ranks"][0]
            self.assertEqual(row["pd_s"], 22)
            self.assertEqual(row["before_pin_wait_s"], 0.75)
            self.assertEqual(row["join_s"], 0.1)

    def test_planned_uses_target_pages(self):
        for page in (4096, 16384, 65536):
            logs = fake("planned", page)
            row = read(logs, "planned")["ranks"][0]
            self.assertEqual(row["takes"], [page])
            self.assertEqual(row["page_size_bytes"], page)
        mixed = fake("planned", 4096)
        mixed[0] = mixed[0].replace(
            "bytes=4096 page_size_bytes=4096", "bytes=65536 page_size_bytes=65536", 1
        )
        with self.assertRaisesRegex(ValueError, "inconsistent target page size"):
            read(mixed, "planned")
        legacy = [s.replace(" page_size_bytes=4096", "") for s in fake("planned")]
        self.assertEqual(read(legacy, "planned")["ranks"][1]["takes"], [8192])
        for invalid in (0, 123, 4096):
            bad = [
                s.replace("page_size_bytes=65536", f"page_size_bytes={invalid}")
                for s in logs
            ]
            with self.assertRaises(ValueError):
                read(bad, "planned")

    def test_invalid_log(self):
        for old, new in (
            ("pd_sync pp=1 tp=0", "pd_sync pp=1 tp=7"),
            ("target_loaded rank=8", "invalid rank=8"),
            ("locked=1", "locked=0"),
            ("PP1 ATTN_CP0 TP0", "PP0 ATTN_CP0 TP0"),
            ("target_loaded rank=9", "target_loaded rank=1"),
        ):
            s = fake()
            s[1] = s[1].replace(old, new, 1)
            with self.assertRaises(ValueError):
                read(s)
        for old, new in (
            ("tp_rank=0", "tp_rank=7"),
            ("gpu_regions=95 remaining=10", "gpu_regions=106 remaining=-1"),
            ("gpu_regions=95 remaining=10", "gpu_regions=0 remaining=105"),
        ):
            logs = fake("candidate")
            logs[0] = logs[0].replace(old, new, 1)
            with self.assertRaises(ValueError):
                read(logs, "candidate")
        for extra in (
            "Falling back to loading weights from disk",
            "Parallel private host allocation failed",
            "The server is fired up and ready to roll!",
        ):
            s = fake()
            s[0] += extra
            with self.assertRaises(ValueError):
                read(s)

        for mode, original in [
            ("control", "mooncake_native"),
            ("candidate", "private_anon"),
        ]:
            logs = fake(mode)
            logs[1] = logs[1].replace(f"mapping={original}", "mapping=shared_anon", 1)
            with self.assertRaisesRegex(ValueError, "mapping"):
                read(logs, mode)

    def test_drift(self):
        a = read(fake())
        for field, value in (
            ("tokens", 42),
            ("protocol", "tcp"),
            ("sizes", [1]),
            ("regions", 11),
        ):
            b = deepcopy(a)
            b["ranks"][14][field] = value
            with self.assertRaises(ValueError):
                compare(a, b)
        s = fake("planned")
        s[0] = s[0].replace(
            "hicache_prefault_take bytes=4096", "hicache_prefault_take bytes=42", 1
        )
        with self.assertRaises(ValueError):
            read(s, "planned")


if __name__ == "__main__":
    unittest.main()
