"""Core round-robin scheduling and overlap cleanup regressions.

Run: python3 test/manual/chunked_prefill/test_prefill_round_robin.py
Requires Python 3.10+. Executes production method bodies with CPU-only doubles;
GPU execution, real TP collectives and RDMA require deployment tests.
"""

import ast
import logging
import math
import runpy
import time
import unittest
from array import array
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3] / "python/sglang/srt"


def extract(path, class_name, names, namespace, extra=()):
    names = names.split()
    tree = ast.parse((ROOT / path).read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    cls.bases, cls.keywords, cls.decorator_list = [], [], []
    cls.body = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert {n.name for n in cls.body} == set(names)
    for n in cls.body:
        n.decorator_list = [
            d
            for d in n.decorator_list
            if isinstance(d, ast.Name) and d.id in {"staticmethod", "property"}
        ]
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    extras = [
        n
        for n in tree.body
        if (isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in extra)
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in extra for t in n.targets)
        )
    ]
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[future, *extras, cls], type_ignores=[])
            ),
            str(ROOT / path),
            "exec",
        ),
        namespace,
    )
    return namespace[class_name]


ADDER_GLOBALS = dict(
    math=math,
    Enum=Enum,
    auto=auto,
    dataclass=dataclass,
    CLIP_MAX_NEW_TOKENS=4096,
    is_cp_sharded_padded=lambda: False,
    beam_decode_budget=lambda req, tokens: tokens,
    get_exec=lambda: NS(features=NS(enable_encoder_swa_bounded_replay=False)),
)
PrefillAdder = extract(
    "managers/scheduler_components/prefill_admission.py",
    "PrefillAdder",
    """ceil_paged_tokens budget_state _update_prefill_budget add_chunked_req
    _add_chunked_req add_one_req _round_robin_can_admit _swa_new_tokens
    _check_prefill_budget _select_prefill_admission _commit_prefill_admission
    rem_total_tokens cur_rem_tokens _admitted_decode_tokens _credited_window_tokens _state_slots_for_req
    _request_rows_for_req _request_slot_reserve_for_req _cuts_bidir_prompt
    _mamba_branch_cut _storage_tokens _prefill_charge _exact_length _replay_len
    floor_chunked_tokens grid_continuation_limit _refused reservable_new_reqs
    _defer_staged_for_capacity_if_idle should_defer batch_is_full_after_rejection""",
    ADDER_GLOBALS,
    extra=("AddReqResult", "_PrefillAdmission"),
)


FixedBudget = extract(
    "mem_cache/prefill_budget.py",
    "PrefillBudget",
    """ceil_paged_tokens remaining_total remaining_current has_capacity request_rows
    state_slots_exhausted admits_more state_slots_fit prepare_state_slots check_prefill
    _future_fits can_allocate_prefill available_chunk_tokens fit_chunk reserve""",
    ADDER_GLOBALS,
)


class Budget(FixedBudget):
    has_state_slots = requires_final_shape_check = prices_by_demand = False
    projects_decodes = unschedulable = False
    state_slot_cost = 0

    def __init__(self, adder):
        self.page_size = adder.page_size
        self.total_offset = self.current_offset = self.pending_state_slots = 0
        self._available_and_evictable = lambda: adder.free


class Adder(PrefillAdder):
    def __init__(self, free, quantum):
        self.round_robin_requests = None
        self.free = free
        self.page_size = 64
        self.memory_budget = Budget(self)
        self.rem_input_tokens = self.rem_chunk_tokens = quantum
        self.new_token_ratio = 1.0
        self.tree_cache = NS(disable=True, lock=Mock(), buffer_pipeline=None)
        self.token_to_kv_pool_allocator = NS(request_slot_reserve=lambda **kw: 0)
        self.chunked_req_waits = self.kv_awaiting_transfer = False
        self.logical_page_size = self.page_size
        self.kv_shard_scratch_spec = self.prefill_cp_dcp_cut_grain = None
        self.mamba_chunk_grid = 1
        self.mamba_branch_checkpoint_grid = None
        self.log_replay_tokens = 0
        self.windows_retire_behind_checkpoints = False
        self.running_batch = Batch()
        self.dllm_config = self.prefill_delayer_single_pass = None
        self.prefill_max_requests = None
        self.can_run_list = []
        self.new_chunked_req = None
        self.log_hit_tokens = self.log_input_tokens = 0
        self.reprocessed_log_hit_tokens = self.reprocessed_log_input_tokens = 0
        self.per_req_token_overhead = self.page_size
        self.exact_chunk_fill = False
        self.chunked_req_limit = None
        self.kv_shard_granule = 0

    def _lock_node(self, node):
        return nullcontext()

    def _check_prefill_tile_budget(self, length):
        return None

    def _account_prefill_cache_admission(self, req, prefix):
        pass

    def _kv_shard_reserve_scratch(self, **kwargs):
        return True


SCHEDULE = NS(
    prefill_max_requests=None,
    enable_mixed_chunk=False,
    enable_dynamic_chunking=False,
    schedule_policy="fcfs",
    launches_before_result=False,
    max_running_requests_cap=None,
)
ADDER_GLOBALS["get_schedule"] = lambda: SCHEDULE
PARALLEL = NS(pp_max_micro_batch_size=32, pp_size=1, tp_rank=0)
MODE = NS(PREFILL="prefill", DECODE="decode", NULL="null")


BatchSteps = extract(
    "managers/schedule_batch.py",
    "ScheduleBatch",
    "add_inflight_step drop_inflight_step",
    {},
)


class Batch(BatchSteps):
    def __init__(self, reqs=(), chunked_req=None):
        self.reqs = list(reqs)
        self.chunked_req = chunked_req
        self.batch_is_full = False
        self.forward_mode = NS(is_extend=lambda: True)

    @classmethod
    def init_new(cls, reqs, *args, chunked_req=None, has_bidir_reqs=False):
        return cls(reqs, chunked_req)

    def is_empty(self):
        return not self.reqs

    def batch_size(self):
        return len(self.reqs)

    def filter_batch(self, reqs_to_exclude):
        self.reqs = [r for r in self.reqs if r not in reqs_to_exclude]

    def prepare_for_extend(self):
        pass


def make_adder(page, cache, allocator, running, ratio, budget, chunk, *args, **kwargs):
    adder = Adder(allocator.free, chunk)
    adder.running_batch = running
    adder.rem_input_tokens = budget
    adder.round_robin_requests = kwargs["round_robin_requests"]
    adder.preempt_list = []
    return adder


def cache_chunk(req, cache, **kwargs):
    req.prefix_len = req.extend_end


def release_metadata(req, allocator):
    if req.metadata_buffer_index >= 0:
        req.cleanup.append("metadata")
        req.metadata_buffer_index = -1


def release_kv(req, cache, **kwargs):
    req.cleanup.append("kv")
    if req.kv.holds_mamba:
        req.cleanup.append("mamba")
    req.kv.holds_kv = req.kv.holds_mamba = False
    req.kv.kv_allocated_len = 0


lists = NS(
    **runpy.run_path(str(ROOT / "managers/scheduler_components/request_list.py"))
)
steps = NS(
    **runpy.run_path(str(ROOT / "managers/scheduler_components/inflight_steps.py"))
)
move = lists.move
Kind = lists.ListKind


AbortMatch = extract("managers/io_struct.py", "AbortReq", "matches", {})


class Abort(NS, AbortMatch):
    abort_message = None
    abort_all = False


Reason = extract("managers/req_types.py", "FINISH_ABORT", "__init__ to_json", {})
ReqState = extract(
    "managers/req.py",
    "Req",
    "extend_len request_finish finish_outside_step finished update_finish_state",
    {},
)


GLOBALS = dict(
    array=array,
    deque=deque,
    partial=partial,
    time=time,
    move=move,
    ListKind=Kind,
    get_schedule=lambda: SCHEDULE,
    get_parallel=lambda: PARALLEL,
    get_disagg=lambda: NS(
        disaggregation_mode="prefill",
        disaggregation_decode_allocation_policy="eager",
        optimistic_prefill_attempts=2,
    ),
    TEST_RETRACT=False,
    shares_memory=lambda allocator: False,
    AddReqResult=ADDER_GLOBALS["AddReqResult"],
    ScheduleBatch=Batch,
    PrefillStats=NS(from_adder=lambda *args, **kwargs: None),
    set_time_batch=lambda *args: None,
    DisaggregationMode=MODE,
    checkpoint_kv_cache=cache_chunk,
    _uses_write_through_cache=lambda cache: False,
    CacheRequestOutcome=NS(ABORT="abort"),
    is_aborted=lambda r: isinstance(r.finished_reason or r.to_finish, Reason),
    prepare_abort=lambda r, message, status_code=None: r.finish_outside_step(
        Reason(message, status_code)
    ),
    maybe_release_metadata_buffer=release_metadata,
    release_kv_cache=release_kv,
    discard_kv_cache_backup=lambda *_: None,
    record_exit=lambda *_: None,
    logger=logging.getLogger(__name__),
    FINISH_ABORT=Reason,
    HTTPStatus=HTTPStatus,
    KVPoll=NS(
        Failed="failed",
        WaitingForInput="ready",
        Transferring="transferring",
        Success="success",
    ),
    should_force_retry=lambda r: False,
    poll_and_all_reduce_attn_cp_tp_group=lambda senders, *args: [
        s.poll() for s in senders
    ],
    poll_and_all_reduce_transfer_release=lambda senders, *args: (
        [s.poll() for s in senders],
        frozenset(),
    ),
    all_reduce_attn_tp_cp=lambda flags, *args: flags,
    is_health_check_generate_req=lambda _: False,
)
Scheduler = extract(
    "managers/scheduler.py",
    "Scheduler",
    """_validate_prefill_round_robin enqueue_prefill_ready reset_prefill_ready_seq_if_idle
    iter_round_robin_requests chunked_req request_lists _abort_waiting _abort_chunked
    _abort_round_robin collect_inflight_reqs _collect_inflight_batches _release_mm_inputs
    get_admission_cap get_max_running_requests get_num_allocatable_reqs _drop_unadmitted_match
    _ack_waiting_health_checks _maybe_log_schedule_decision _get_new_batch_prefill_raw
    process_pending_chunked_abort abort_request pause_generation continue_generation
    _poll_timeout_aborts""",
    GLOBALS,
)
Prefill = extract(
    "disaggregation/prefill.py",
    "SchedulerDisaggregationPrefillMixin",
    """process_prefill_chunk has_bootstrapped_waiting_req resolve_waiting_queue_bootstrap
    has_pending_prefill_result defer_round_robin_action checkpoint_disagg_prefill
    process_pending_round_robin_actions process_disagg_prefill_transfer_queue
    process_batch_result_disagg_prefill handle_bootstrap_failure optimistic_release_and_requeue
    _retire_aborted_prefill_result _abort_prefill_transfer _forget_early_sent_last_chunk
    queue_aborted_prefill_transfer _source_drained _poll_prefill_release _apply_deferred_frees
    handle_inflight_transfer_failure _release_failed_transfer_req""",
    GLOBALS,
    extra=("_abort_prefill_sender",),
)
Retirer = extract(
    "managers/scheduler_components/request_retirer.py",
    "RequestRetirer",
    "__init__ release _detach",
    GLOBALS,
    extra=("_leave_owner_list", "run_release_ops", "stream_then_release"),
)
PauseState = extract(
    "managers/scheduler_components/pause_state.py",
    "PauseState",
    "__init__ pause paused start_window resume",
    GLOBALS,
    extra=("PAUSE_WINDOWS_MAX",),
)


class Req(ReqState):
    def __init__(self, name, length, prefix=0):
        self.full_untruncated_fill_ids = range(length)
        self.origin_input_ids = range(length)
        self.prefix_len = self.extend_end = prefix
        self.owner_list = self.mm_demand = self.session = self.multimodal_inputs = None
        self.input_embeds = self.finished_len = self.discard_output_reason = None
        self.window_host_hit_lengths = {}
        self.bidir_prefix_len = -1
        self.pp_linker_verdict_pending = False
        self.bootstrap_room = name
        self.finished_reason = None
        self.reset_for_retract = Mock()
        self.release_mm_inputs_on_abort = Mock()
        self.get_mm_token_counts = Mock()
        self.output_ids = []
        self.kv = NS(kv_allocated_len=prefix, req_pool_idx=0 if prefix else None)
        self.sampling_params = NS(max_new_tokens=1, ignore_eos=False)
        self.host_hit_length = 0
        self.retracted_stain = False
        self.last_node = None
        self.rid = name
        self.prefill_ready_seq = None
        self.inflight_steps = 0
        self.kv.holds_kv = prefix > 0
        self.kv.holds_mamba = False
        self.beam_group = None
        self.token_indices_to_pool = None
        self.pending_bootstrap = False
        self.cleanup = []
        self.matches = []
        self.disagg_kv_sender = NS(
            poll=Mock(return_value="ready"),
            abort=Mock(side_effect=self.abort_sender),
            clear=lambda: self.cleanup.append("clear"),
            failure_exception=Mock(),
            is_source_release_safe=Mock(return_value=True),
        )
        self.time_stats = NS(
            trace_ctx=NS(abort=Mock()),
            set_completion_time=Mock(),
            set_last_chunked_prefill_finish_time=Mock(),
            set_prefill_finished_time=Mock(),
        )
        self.metadata_buffer_index = 0
        self.return_logprob = False
        self.to_finish = None
        self.seqlen = length
        self.kv.cache_protected_len = 0
        self.cache_request_handle = object()
        self.swa_host_hit_length = 0
        self.skip_radix_cache_insert = False

    def _compute_max_prefix_len(self, input_len):
        return input_len

    def advance_cache_request_handle(self):
        self.cache_request_handle = object()

    def abort_sender(self):
        self.disagg_kv_sender.poll.return_value = "failed"

    def needs_host_load_back(self):
        return False

    def init_next_round_input(self, tree_cache=None, *, defer_cow_slot=False):
        self.matches.append(tree_cache)


class Harness(Scheduler, Prefill):
    def __init__(self, free=4096, rows=32, chunk=128, enabled=True):
        self.enable_chunked_prefill_round_robin = enabled
        self.waiting_queue = lists.IndexedReqList(
            Kind.WAITING, abort=self._abort_waiting
        )
        self.suspended_prefill_queue = lists.IndexedReqList(
            Kind.PREFILL_SUSPENDED, abort=self._abort_round_robin
        )
        self.chunked_reqs = lists.IndexedReqList(
            Kind.CHUNKED, abort=self._abort_chunked
        )
        self.running_reqs = lists.KeyedReqList(Kind.DECODING)
        self.prefill_launched_reqs = lists.KeyedReqList(Kind.PREFILL_LAUNCHED)
        self._pending_round_robin_actions = lists.ActionReqList(Kind.PREFILL_RR_PENDING)
        self.disagg_prefill_transfer_queue = lists.IndexedReqList(
            Kind.PD_SENDING, abort=self._abort_prefill_transfer
        )
        self.disagg_decode_prealloc_queue = self.disagg_decode_transfer_queue = None
        self.hisparse_coordinator = self.uocr_runtime = self.deferred_responses = (
            self.decode_offload_manager
        ) = None
        self.disagg_prefill_early_sent_rids = set()
        self.disagg_prefill_deferred_frees = {}
        self.pause_state = PauseState()
        self.enable_continuous_input_polling = self.log_schedule_decisions = False
        self.sampling_params_pool = Mock()
        self.invariant_checker = Mock()
        self.beam_coordinator = NS(
            pending_member_rows=lambda batch: 0,
            pending_member_rows_of=lambda reqs: 0,
            retire_group=Mock(),
        )
        self.metrics_reporter = NS(enable_metrics=False)
        self._pending_chunked_abort_req = None
        self._prefill_ready_seq = 0
        self.running_batch = Batch()
        self.last_batch = None
        self.inflight_steps = steps.InflightSteps()
        SCHEDULE.launches_before_result = False
        self.enable_hierarchical_cache = self.enable_unified_cache_external_linker = (
            False
        )
        self.enable_hicache_storage = self.enable_lmcache = (
            self.enable_priority_preemption
        ) = self.is_hybrid_swa = False
        self.enable_priority_scheduling = self.enable_lora = False
        self.is_mixed_chunk = False
        self.dllm_config = self.min_free_slots_delayer = self.dynamic_chunk_sizer = None
        self.grammar_manager = NS(
            has_waiting_grammars=lambda: False,
            grammar_queue=lists.IndexedReqList(Kind.GRAMMAR),
        )
        self.schedule_planner = NS(
            calc_priority=lambda queue, *args, **kwargs: list(queue),
            chunked_req_limit=lambda *args, **kwargs: None,
            poll_storage_prefetches=Mock(),
            bounded_lpm_active=False,
        )
        self.get_prefill_adder_class = lambda: make_adder
        self.processed_tokens_counter = 0
        self.chunked_prefill_size = chunk
        self.tp_worker = NS(model_runner=NS(attn_backend=NS(), prefill_aware_swa=False))
        self.page_size = 64
        self.tree_cache = NS(
            buffer_pipeline=None,
            storage_prefetch_retries=None,
            finish=Mock(),
            supports_mamba=lambda: False,
        )
        self.token_to_kv_pool_allocator = NS(free=free, state_slots=None)
        self.req_to_token_pool = NS(available_size=lambda: rows)
        self.new_token_ratio_tracker = NS(current=1.0)
        self.max_prefill_tokens = chunk
        self.priority_scheduling_preemption_threshold = 0
        self.max_prefill_bs = self.max_running_requests = 32
        self.truncation_align_size = None
        self.model_config = None
        self.spec_algorithm = NS(is_none=lambda: True)
        self.load_inquirer = NS(_get_num_pending_tokens=lambda **kwargs: 0)
        self.disaggregation_mode = MODE.PREFILL
        self.mm_receiver = None
        self.disagg_prefill_bootstrap_queue = NS(
            queue=lists.IndexedReqList(Kind.PD_BOOTSTRAP),
            room_waiters=lists.IndexedReqList(Kind.PD_ROOM_WAITERS),
            finalize_bootstrap=self.finalize_bootstrap,
        )
        self.req_to_metadata_buffer_idx_allocator = None
        self.outputs = []
        self.output_streamer = NS(
            stream_output=lambda reqs, *args: self.outputs.extend(reqs)
        )
        self.request_retirer = Retirer(
            tree_cache=self.tree_cache,
            beam_coordinator=self.beam_coordinator,
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=self.sampling_params_pool,
            send_abort_output=None,
            stream_output=self.output_streamer.stream_output,
        )
        self.check_bootstrap = lambda req: not req.pending_bootstrap
        self.send_kv = Mock()
        self.attn_cp_cpu_group = self.attn_tp_cpu_group = None

    def finalize_bootstrap(self, req):
        req.pending_bootstrap = False

    def queue_step(self, batch, result):
        batch.add_inflight_step()
        self.inflight_steps.push(steps.InflightStep(batch, result))

    def process_step(self):
        step = self.inflight_steps.popleft()
        self.process_batch_result_disagg_prefill(step.batch, step.result)
        step.batch.drop_inflight_step()

    def suspend(self, req):
        req.prefill_ready_seq = self._prefill_ready_seq
        self._prefill_ready_seq += 1
        move([req], self.suspended_prefill_queue)

    def batch(self):
        batch = self._get_new_batch_prefill_raw(None, self.running_batch)[0]
        if batch is not None:
            batch.add_inflight_step()
        return batch

    def complete(self, batch):
        for req in batch.reqs:
            req.kv.holds_kv = True
            req.kv.kv_allocated_len = req.extend_end
        batch.drop_inflight_step()
        self.last_batch = batch


class RoundRobinTests(unittest.TestCase):
    def test_resume_rejected_without_appending(self):
        for location in ("mixed", "suspended", "current"):
            with self.subTest(location=location):
                s = Harness()
                req = Req("resume", 384, prefix=64)
                fresh = Req("fresh", 64)
                if location == "mixed":
                    s.enqueue_prefill_ready([fresh])
                if location == "current":
                    move([req], s.chunked_reqs)
                else:
                    s.suspend(req)
                seq = req.prefill_ready_seq
                count = req.inflight_steps
                # Fresh admission still fits, but this continuation cannot get KV.
                with patch.object(Budget, "available_chunk_tokens", return_value=None):
                    batch = s.batch()
                if location == "mixed":
                    self.assertEqual(batch.reqs, [fresh])
                else:
                    self.assertIsNone(batch)
                self.assertEqual(req.inflight_steps, count)
                self.assertEqual(req.prefill_ready_seq, seq)
                self.assertIs(s.chunked_req, req if location == "current" else None)
                self.assertEqual(
                    list(s.suspended_prefill_queue),
                    [] if location == "current" else [req],
                )
                batch = s.batch()
                self.assertEqual(batch.reqs.count(req), 1)
                self.assertNotIn(req, s.suspended_prefill_queue)
                self.assertEqual(req.inflight_steps, count + 1)

    def test_suspended_running_timeout(self):
        s = Harness()
        s.ps = NS(pp_size=1)
        expired, recent, unstarted, done = [
            Req(n, 128) for n in ("old", "new", "zero", "done")
        ]
        for req, entry in zip((expired, recent, unstarted, done), (1, 99, 0, 1)):
            req.time_stats.forward_entry_time = entry
        done.finished = lambda: True
        move([expired, recent, unstarted, done], s.suspended_prefill_queue)
        waiting = Req("waiting", 128)
        waiting.time_stats.wait_queue_entry_time = 1
        move([waiting], s.waiting_queue)
        running_timeout = NS(get=lambda: 10)
        with patch.dict(
            GLOBALS,
            get_parallel=lambda: NS(pp_size=s.ps.pp_size, pp_max_micro_batch_size=32),
            envs=NS(
                SGLANG_REQ_WAITING_TIMEOUT=NS(get=lambda: 0),
                SGLANG_REQ_RUNNING_TIMEOUT=running_timeout,
            ),
            time=NS(perf_counter=lambda: 100),
            AbortReq=Abort,
        ):
            self.assertEqual([r.rid for r in s._poll_timeout_aborts()], [expired.rid])
            s.last_batch = Batch([expired])
            aborts = s._poll_timeout_aborts()
            self.assertEqual(len(aborts), 1)
            self.assertEqual(aborts[0].finished_reason["status_code"], 503)
            self.assertEqual(
                aborts[0].abort_message, "Request running timeout reached."
            )
            s.enable_chunked_prefill_round_robin = False
            s.last_batch = None
            self.assertEqual(s._poll_timeout_aborts(), [])
            s.ps.pp_size = 2
            s.running_mbs, s.mbs = [Batch([expired])], [None]
            self.assertEqual([r.rid for r in s._poll_timeout_aborts()], [expired.rid])
            running_timeout.get = lambda: 0
            self.assertEqual(s._poll_timeout_aborts(), [])
            GLOBALS["envs"].SGLANG_REQ_WAITING_TIMEOUT.get = lambda: 10
            self.assertEqual([r.rid for r in s._poll_timeout_aborts()], [waiting.rid])
        s.enable_chunked_prefill_round_robin = True
        s.last_batch = None
        expired.kv.holds_kv = True
        expired.kv.kv_allocated_len = 64
        aborts[0].abort_all = False
        s.abort_request(aborts[0])
        self.assertNotIn(expired, s.suspended_prefill_queue)
        self.assertEqual(s.process_disagg_prefill_transfer_queue(), [expired])
        self.assertEqual(s.outputs, [expired])
        self.assertEqual(
            expired.finished_reason.message, "Request running timeout reached."
        )
        self.assertEqual(expired.finished_reason.status_code, 503)
        self.assertFalse(expired.kv.holds_kv)
        self.assertEqual(expired.metadata_buffer_index, -1)

    def test_round_robin_configuration_limits(self):
        valid = dict(
            enable_chunked_prefill_round_robin=True,
            ps=NS(pp_size=1),
            is_hybrid_swa=False,
            chunked_prefill_size=128,
        )
        Scheduler._validate_prefill_round_robin(NS(**valid))
        for field, value in (
            ("disaggregation_mode", MODE.NULL),
            ("disaggregation_mode", MODE.DECODE),
            ("ps", NS(pp_size=2)),
            ("is_hybrid_swa", True),
            ("chunked_prefill_size", None),
        ):
            with self.subTest(field=field, value=value):
                config = dict(valid, **{field: value})
                mode = config.pop("disaggregation_mode", MODE.PREFILL)
                with patch.dict(
                    GLOBALS,
                    get_disagg=lambda: NS(disaggregation_mode=mode),
                    get_parallel=lambda: config["ps"],
                ):
                    with self.assertRaises(ValueError):
                        Scheduler._validate_prefill_round_robin(NS(**config))
                    config["enable_chunked_prefill_round_robin"] = False
                    Scheduler._validate_prefill_round_robin(NS(**config))

    def test_bootstrap_failures_are_removed_in_one_batch(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                s = Harness()
                SCHEDULE.launches_before_result = overlap
                a, b, live = [Req(name, 128) for name in ("a", "b", "live")]
                s.enqueue_prefill_ready([a])
                s.suspend(b)
                s.suspend(live)
                for req in (a, b):
                    req.disagg_kv_sender.poll.return_value = "failed"
                live.disagg_kv_sender.poll.return_value = "transferring"
                if overlap:
                    s.queue_step(Batch([b], b), None)
                s.resolve_waiting_queue_bootstrap()
                self.assertFalse(s.waiting_queue)
                self.assertEqual(list(s.suspended_prefill_queue), [live])
                if overlap:
                    self.assertEqual(
                        s._pending_round_robin_actions[b], "bootstrap_failure"
                    )
                    self.assertEqual(list(s.disagg_prefill_transfer_queue), [a])
                    s.inflight_steps.popleft().batch.drop_inflight_step()
                    s.process_pending_round_robin_actions()
                self.assertEqual(s.process_disagg_prefill_transfer_queue(), [a, b])
                self.assertEqual(s.outputs, [a, b])

    def test_reservation_uses_planned_end_without_double_counting(self):
        other, candidate = Req("other", 257, prefix=64), Req("new", 128)
        # One 193-token remainder (256 + 64 + 1) and one fresh request
        # (128 + 64 + 1) need 514 tokens, even with the duplicate reference.
        adder = Adder(513, 256)
        adder.round_robin_requests = (other, other)
        self.assertFalse(adder._round_robin_can_admit(candidate, state_slots=0))
        adder.free = 514
        self.assertTrue(adder._round_robin_can_admit(candidate, state_slots=0))
        self.assertIsNone(adder.add_chunked_req(other))
        self.assertEqual(other.extend_end, 257)
        self.assertTrue(adder._round_robin_can_admit(candidate, state_slots=0))
        self.assertEqual(adder.memory_budget.total_offset, 321)

    def test_fresh_before_yield_and_uncontested_number(self):
        s = Harness()
        a, b = Req("a", 384), Req("b", 64)
        s.enqueue_prefill_ready([a])
        batch = s.batch()
        s.complete(batch)
        s.process_prefill_chunk(batch, s.running_batch)
        self.assertIs(s.chunked_req, a)
        self.assertEqual(a.prefill_ready_seq, 0)
        s.enqueue_prefill_ready([b])
        s.process_prefill_chunk(None, s.running_batch)
        self.assertLess(b.prefill_ready_seq, a.prefill_ready_seq)
        batch = s.batch()
        self.assertEqual(batch.reqs, [b, a])
        self.assertIs(batch.chunked_req, a)
        self.assertEqual(a.matches, [s.tree_cache, None])
        self.assertEqual(a.inflight_steps, 1)

    def test_resumed_and_fresh_requests_keep_pooling_modes_separate(self):
        for resume_first in (False, True):
            with self.subTest(resume_first=resume_first):
                s = Harness()
                resumed = Req("resumed", 64, prefix=32)
                resumed.token_indices_to_pool = [0]
                fresh = Req("fresh", 32)
                if resume_first:
                    s.suspend(resumed)
                    s.enqueue_prefill_ready([fresh])
                else:
                    s.enqueue_prefill_ready([fresh])
                    s.suspend(resumed)

                batch = s.batch()
                self.assertEqual(batch.reqs, [resumed] if resume_first else [fresh])
                self.assertEqual(list(s.waiting_queue), [fresh] if resume_first else [])
                self.assertEqual(
                    list(s.suspended_prefill_queue),
                    [] if resume_first else [resumed],
                )

    def test_long_long_short_and_no_second_middle(self):
        s = Harness()
        a, b, c = Req("a", 384), Req("b", 384), Req("c", 32)
        s.enqueue_prefill_ready([a, b, c])
        order = []
        for _ in range(3):
            batch = s.batch()
            order += [r.rid for r in batch.reqs]
            self.assertLessEqual(sum(r.extend_end < r.seqlen for r in batch.reqs), 1)
            s.complete(batch)
            s.process_prefill_chunk(batch, s.running_batch)
        self.assertEqual(order, ["a", "b", "c", "a"])
        self.assertEqual(list(s.waiting_queue), [])

    def test_pressure_or_zero_rows_preserves_fresh_fifo(self):
        for free, rows in ((256, 32), (4096, 0)):
            s = Harness(free=free, rows=rows)
            b, a = Req("b", 200), Req("a", 256, prefix=128)
            s.enqueue_prefill_ready([b])
            s.suspend(a)
            s.running_batch.batch_is_full = True
            batch = s.batch()
            self.assertEqual(batch.reqs, [a])
            self.assertEqual(list(s.waiting_queue), [b])
            self.assertEqual(b.prefill_ready_seq, 0)
            self.assertIsNone(s.chunked_req)

    def test_final_then_new_middle_commits_on_budget_exhaustion(self):
        s = Harness()
        a, b = Req("a", 128, prefix=64), Req("b", 256)
        s.suspend(a)
        s.enqueue_prefill_ready([b])
        batch = s.batch()
        self.assertEqual(batch.reqs, [a, b])
        self.assertIs(s.chunked_req, b)
        self.assertFalse(s.suspended_prefill_queue)
        self.assertEqual(b.inflight_steps, 1)

    def test_counter_resets_only_at_empty_boundary(self):
        s = Harness()
        a = Req("a", 256, prefix=64)
        s.suspend(a)
        s.reset_prefill_ready_seq_if_idle()
        self.assertEqual(s._prefill_ready_seq, 1)
        move([a], s.prefill_launched_reqs)
        s.reset_prefill_ready_seq_if_idle()
        s.enqueue_prefill_ready([a])
        self.assertEqual(a.prefill_ready_seq, 0)

    def test_abort_suspended_keeps_current_and_releases_once(self):
        s = Harness()
        a, b = Req("a", 256, prefix=64), Req("b", 256, prefix=64)
        s.suspend(a)
        move([b], s.chunked_reqs)
        abort = Abort(rid="a", abort_all=False, abort_message=None)
        s.abort_request(abort)
        s.abort_request(abort)
        self.assertFalse(s._pending_round_robin_actions)
        s.process_pending_chunked_abort()
        s.process_pending_chunked_abort()
        self.assertIs(s.chunked_req, b)
        self.assertEqual(s.process_disagg_prefill_transfer_queue(), [a])
        self.assertEqual(s.process_disagg_prefill_transfer_queue(), [])
        self.assertEqual(a.cleanup, ["clear", "kv", "metadata"])
        self.assertEqual(s.outputs, [a])
        self.assertFalse(s.suspended_prefill_queue)

    def test_disabled_preserves_current_first(self):
        s = Harness(enabled=False)
        a, b = Req("a", 384, prefix=128), Req("b", 32)
        move([a], s.chunked_reqs)
        s.enqueue_prefill_ready([b])
        self.assertIsNone(b.prefill_ready_seq)
        self.assertEqual(s.batch().reqs, [a])
        s.process_prefill_chunk(None, s.running_batch)
        self.assertIs(s.chunked_req, a)
        self.assertEqual(list(s.suspended_prefill_queue), [])


class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.s = Harness()
        SCHEDULE.launches_before_result = True
        self.s.spec_algorithm = NS(is_eagle=lambda: False)
        self.s.batch_result_processor = NS(
            snapshot_auxiliary_output_starts=lambda *args: None,
            move_logprobs_to_cpu=lambda **kwargs: None,
        )
        self.s.metrics_reporter = Mock(enable_metrics=False)
        self.s.maybe_send_health_check_signal = Mock()

    def result(self, batch):
        batch.spec_info = NS()
        batch.prefill_stats = None
        batch.dp_cooperation_info = None
        return NS(
            kv_weight_version_record=None,
            logits_output=None,
            next_token_ids=NS(tolist=lambda: [1] * len(batch.reqs)),
            extend_input_len_per_req=None,
            extend_logprob_start_len_per_req=None,
            copy_done=Mock(),
            auxiliary_host_output=None,
            routed_experts_output=None,
            indexer_topk_output=None,
            next_draft_input=batch.spec_info,
            can_run_cuda_graph=False,
        )

    def request(self, name):
        return Req(name, 384, prefix=128)

    def test_abort_cache_cleanup_finishes_request_for_all_cache_modes(self):
        for flag in (
            None,
            "enable_hierarchical_cache",
            "enable_hicache_storage",
            "enable_unified_cache_external_linker",
        ):
            with self.subTest(flag=flag):
                self.setUp()
                s = self.s
                req = self.request("cache")
                s.suspend(req)
                if flag:
                    setattr(s, flag, True)

                def cache_cleanup(handle, outcome):
                    self.assertIs(handle, req.cache_request_handle)
                    self.assertEqual(outcome, "abort")
                    self.assertTrue(req.kv.holds_kv)
                    # U releases the metadata row after streaming and retiring KV.
                    self.assertEqual(req.metadata_buffer_index, 0)

                s.tree_cache.finish = Mock(side_effect=cache_cleanup)
                s.tree_cache.release_aborted_request = Mock(side_effect=cache_cleanup)
                batch = Batch([req], req)
                result = self.result(batch)
                s.queue_step(batch, result)
                abort = Abort(rid=req.rid, abort_all=False, abort_message="cancelled")
                s.abort_request(abort)
                req.time_stats.trace_ctx.abort.assert_called_once_with(
                    abort_info=req.to_finish
                )
                self.assertEqual(
                    (req.to_finish.message, req.to_finish.status_code),
                    ("cancelled", 503),
                )
                s.tree_cache.finish.assert_not_called()
                s.tree_cache.release_aborted_request.assert_not_called()
                self.assertTrue(req.kv.holds_kv)
                s.process_step()
                s.process_pending_round_robin_actions()
                s.abort_request(abort)
                s.process_pending_round_robin_actions()
                self.assertEqual(s.process_disagg_prefill_transfer_queue(), [req])
                self.assertEqual(s.process_disagg_prefill_transfer_queue(), [])
                s.tree_cache.finish.assert_called_once_with(
                    req.cache_request_handle, "abort"
                )
                s.tree_cache.release_aborted_request.assert_not_called()
                self.assertFalse(req.kv.holds_kv)
                self.assertEqual(req.cleanup.count("kv"), 1)
                self.assertEqual(s.outputs, [req])
                self.assertEqual(req.metadata_buffer_index, -1)
                self.assertEqual(req.finished_reason.message, "cancelled")

    def test_result_terminal_action_is_removed_before_next_admission(self):
        s = self.s
        a = self.request("a")
        live = Req("live", 64)
        s.suspend(a)
        s.enqueue_prefill_ready([live])
        a.to_finish = Reason()
        batch = Batch([a], None)
        s.queue_step(batch, self.result(batch))
        s.process_step()
        self.assertEqual(s._pending_round_robin_actions[a], "retire")
        self.assertIs(a.owner_list, s._pending_round_robin_actions)
        self.assertEqual(a.cleanup, [])
        s.process_pending_round_robin_actions()
        self.assertNotIn(a, s.suspended_prefill_queue)
        self.assertEqual(s.process_disagg_prefill_transfer_queue(), [a])
        self.assertEqual(a.cleanup.count("kv"), 1)
        self.assertEqual(s.batch().reqs, [live])

    def test_paused_abort_without_result_releases_immediately(self):
        for with_mamba in (False, True):
            with self.subTest(with_mamba=with_mamba):
                self.setUp()
                s = self.s
                req = self.request("parked")
                req.kv.holds_mamba = with_mamba
                s.suspend(req)
                s.last_batch = Batch([req])
                s.pause_generation(NS(mode="in_place"))
                self.assertTrue(s.pause_state.paused)
                s.abort_request(
                    Abort(rid=req.rid, abort_all=False, abort_message="cancelled")
                )
                self.assertFalse(s._pending_round_robin_actions)
                self.assertIs(req.owner_list, s.disagg_prefill_transfer_queue)
                self.assertEqual(s.process_disagg_prefill_transfer_queue(), [req])
                self.assertEqual(s.outputs, [req])
                self.assertEqual(req.cleanup.count("kv"), 1)
                self.assertEqual(req.cleanup.count("metadata"), 1)
                self.assertEqual(
                    (req.finished_reason.message, req.finished_reason.status_code),
                    ("cancelled", 503),
                )
                req.disagg_kv_sender.abort.assert_called()
                self.assertEqual(req.cleanup.count("clear"), 1)
                s.abort_request(
                    Abort(rid=req.rid, abort_all=False, abort_message="again")
                )
                self.assertEqual(s.outputs, [req])
                self.assertEqual(req.cleanup.count("kv"), 1)
                self.assertEqual(
                    (req.finished_reason.message, req.finished_reason.status_code),
                    ("cancelled", 503),
                )
                self.assertFalse(req.kv.holds_kv)
                self.assertFalse(req.kv.holds_mamba)
                self.assertEqual(req.metadata_buffer_index, -1)
                self.assertEqual(req.cleanup.count("mamba"), int(with_mamba))
                self.assertIs(
                    req.time_stats.trace_ctx.abort.call_args_list[0].kwargs[
                        "abort_info"
                    ],
                    req.finished_reason,
                )

    def test_abort_waits_for_result_then_releases_once(self):
        for paused in (False, True):
            with self.subTest(paused=paused):
                self.setUp()
                s = self.s
                a = self.request("a")
                b = self.request("b")
                old, new = Batch([a], a), Batch([b], b)
                result = self.result(old)
                result.copy_done.synchronize.side_effect = lambda: self.assertEqual(
                    a.cleanup, []
                )
                s.queue_step(old, result)
                move([a], s.chunked_reqs)
                if paused:
                    s.pause_generation(NS(mode="in_place"))
                s.abort_request(Abort(rid="a", abort_all=False, abort_message=None))
                if not paused:
                    s.process_pending_chunked_abort()
                self.assertIsNone(s.chunked_req)
                self.assertEqual(a.cleanup, [])
                if paused:
                    self.assertEqual(s.outputs, [])
                    self.assertTrue(a.kv.holds_kv)
                    self.assertEqual(a.metadata_buffer_index, 0)
                    s.continue_generation(NS(torch_empty_cache=False))
                    self.assertFalse(s.pause_state.paused)
                # Next batch launches before A's result is processed.
                s.queue_step(new, self.result(new))
                s.process_step()
                result.copy_done.synchronize.assert_called_once()
                self.assertEqual(a.inflight_steps, 0)
                a.disagg_kv_sender.is_source_release_safe.return_value = False
                s.process_pending_round_robin_actions()
                self.assertEqual(s.process_disagg_prefill_transfer_queue(), [])
                self.assertEqual(a.cleanup, [])
                self.assertTrue(a.kv.holds_kv)
                self.assertEqual(a.metadata_buffer_index, 0)
                s.process_pending_round_robin_actions()
                a.disagg_kv_sender.is_source_release_safe.return_value = True
                self.assertEqual(s.process_disagg_prefill_transfer_queue(), [a])
                self.assertEqual(a.cleanup.count("kv"), 1)
                self.assertEqual(s.outputs, [a])
                self.assertEqual(s.inflight_steps.oldest().batch.reqs, [b])

    def test_abort_finds_final_result_without_current_or_suspended(self):
        s = self.s
        a = self.request("final")
        move([a], s.prefill_launched_reqs)
        batch = Batch([a])
        result = self.result(batch)
        s.queue_step(batch, result)
        s.abort_request(Abort(rid=a.rid, abort_all=False, abort_message=None))
        self.assertNotIn(a, s._pending_round_robin_actions)
        s.process_pending_chunked_abort()
        self.assertEqual(a.cleanup, [])
        s.process_step()
        s.process_pending_round_robin_actions()
        self.assertEqual(s.process_disagg_prefill_transfer_queue(), [a])
        self.assertEqual(s.outputs, [a])
        s.send_kv.assert_not_called()

    def test_abort_all_waits_for_last_result_and_preserves_terminal_reason(self):
        s = self.s
        a = self.request("two-results")
        batches = [Batch([a], a), Batch([a], a)]
        results = [self.result(batch) for batch in batches]
        for batch, result in zip(batches, results):
            s.queue_step(batch, result)
        s.suspend(a)
        # Abort-all must also reach a different RID that shares neither its
        # timeout reason nor the deferred bootstrap failure below.
        other = self.request("another-request")
        s.suspend(other)
        pending = self.request("already-failed")
        reason = pending.to_finish = Reason("original-failure", 500)
        s.suspend(pending)
        s.queue_step(Batch([pending], pending), None)
        s.defer_round_robin_action(pending, "bootstrap_failure")
        abort = Abort(rid=a.rid, abort_all=True, abort_message="timeout")
        s.abort_request(abort)
        reason_after_first_abort = a.to_finish
        self.assertIs(other.owner_list, s.disagg_prefill_transfer_queue)
        self.assertEqual(other.finished_reason.message, "Aborted")
        self.assertIsNone(other.finished_reason.status_code)
        self.assertEqual(s.process_disagg_prefill_transfer_queue(), [other])
        s.abort_request(Abort(rid="", abort_all=True, abort_message="second timeout"))
        self.assertIs(a.to_finish, reason_after_first_abort)
        self.assertEqual(
            (a.to_finish.message, a.to_finish.status_code), ("timeout", 503)
        )
        self.assertIs(pending.to_finish, reason)
        pending.time_stats.trace_ctx.abort.assert_not_called()
        self.assertEqual(s._pending_round_robin_actions[pending], "bootstrap_failure")
        for i, (batch, result) in enumerate(zip(batches, results)):
            s.process_step()
            result.copy_done.synchronize.assert_called_once()
            self.assertEqual(a.inflight_steps, 1 - i)
            self.assertEqual(s._pending_round_robin_actions[a], "retire")
            self.assertEqual(a.cleanup, [])
            if i == 0:
                s.process_pending_round_robin_actions()
                self.assertEqual(s.process_disagg_prefill_transfer_queue(), [])
                self.assertTrue(a.kv.holds_kv)
        s.process_pending_round_robin_actions()
        self.assertEqual(s.process_disagg_prefill_transfer_queue(), [a])
        self.assertIs(a.finished_reason, reason_after_first_abort)
        self.assertIs(pending.to_finish, reason)
        self.assertEqual(s.outputs, [other, a])
        self.assertEqual(a.cleanup.count("kv"), 1)
        s.send_kv.assert_not_called()

    def test_abort_inflight_uses_existing_sender_path(self):
        s = self.s
        a = self.request("inflight")
        move([a], s.disagg_prefill_transfer_queue)
        s.queue_step(Batch([a]), None)
        s.abort_request(Abort(rid=a.rid, abort_all=False, abort_message=None))
        a.disagg_kv_sender.abort.assert_called_once()
        self.assertFalse(s._pending_round_robin_actions)
        self.assertEqual(a.cleanup, [])
        self.assertEqual(list(s.disagg_prefill_transfer_queue), [a])

    def test_bootstrap_yield_uses_native_retry_after_admission(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                self.setUp()
                s = self.s
                SCHEDULE.launches_before_result = overlap
                s.metrics_reporter.enable_metrics = False
                a, b = self.request("a"), Req("b", 64)
                a.pending_bootstrap = True
                a.prefill_attempt_count = 0
                a.inflight_steps = 0
                a.prefix_len = a.extend_end = 0
                a.kv.kv_allocated_len = 0
                a.kv.req_pool_idx = None
                a.kv.holds_kv = False
                a.reset_for_retract = Mock(
                    side_effect=lambda: setattr(a.kv, "holds_kv", False)
                )
                a.time_stats.reset_prefill_retry_time = Mock()
                a.time_stats.set_wait_queue_entry_time = Mock()
                retry = s.optimistic_release_and_requeue = Mock(
                    wraps=lambda req: Prefill.optimistic_release_and_requeue(s, req)
                )
                s.enqueue_prefill_ready([a])
                batch = s.batch()
                self.assertIs(s.chunked_req, a)
                a.kv.holds_kv = True
                a.kv.kv_allocated_len = a.extend_end
                # The result owns an independent snapshot, as in the real loop.
                snapshot = Batch(batch.reqs, batch.chunked_req)
                snapshot.launched_reqs = batch.launched_reqs
                result = self.result(snapshot)
                if overlap:
                    s.inflight_steps.push(steps.InflightStep(snapshot, result))
                    result.copy_done.synchronize.side_effect = lambda: (
                        retry.assert_not_called()
                    )
                else:
                    s.process_batch_result_disagg_prefill(snapshot, result)
                    snapshot.drop_inflight_step()
                s.enqueue_prefill_ready([b])
                s.process_prefill_chunk(batch, s.running_batch)
                self.assertIsNone(s.chunked_req)
                if overlap:
                    retry.assert_not_called()
                    self.assertEqual(a.cleanup, [])
                    next_batch = s.batch()
                    self.assertEqual(next_batch.reqs, [b])
                    s.inflight_steps.push(
                        steps.InflightStep(next_batch, self.result(next_batch))
                    )
                    s.process_step()
                retry.assert_called_once_with(a)
                a.reset_for_retract.assert_called_once()
                self.assertEqual(a.cleanup.count("kv"), 1)
                self.assertFalse(a.kv.holds_kv)
                self.assertEqual(a.start_send_idx, 0)
                self.assertEqual(a.end_send_idx, -1)
                self.assertEqual(a.prefill_attempt_count, 1)
                self.assertIs(s.waiting_queue[-1], a)
                self.assertEqual(list(s.suspended_prefill_queue), [])
                s.send_kv.assert_not_called()

    def test_pending_bootstrap_without_ready_competitor_keeps_slot(self):
        s = self.s
        a, b = self.request("a"), self.request("b")
        a.pending_bootstrap = b.pending_bootstrap = True
        move([a], s.chunked_reqs)
        s.enqueue_prefill_ready([b])
        s.process_prefill_chunk(None, s.running_batch)
        self.assertIs(s.chunked_req, a)
        self.assertEqual(list(s.suspended_prefill_queue), [])
        self.assertEqual(a.cleanup, [])
        s.send_kv.assert_not_called()

    def test_bootstrap_failure_waits_for_result(self):
        s = self.s
        a = self.request("a")
        a.pending_bootstrap = True
        move([a], s.chunked_reqs)
        batch = Batch([a], a)
        result = self.result(batch)
        s.queue_step(batch, result)

        def fail_bootstrap(req):
            Prefill.handle_bootstrap_failure(s, req)
            return False

        s.check_bootstrap = fail_bootstrap
        retry = s.optimistic_release_and_requeue = Mock()
        s.process_prefill_chunk(None, s.running_batch)
        self.assertIsNone(s.chunked_req)
        self.assertEqual(s._pending_round_robin_actions[a], "bootstrap_failure")
        finish = s.handle_bootstrap_failure = Mock(wraps=s.handle_bootstrap_failure)
        s.process_pending_round_robin_actions()
        finish.assert_not_called()
        self.assertEqual(a.cleanup, [])
        s.process_step()
        s.process_pending_round_robin_actions()
        s.process_pending_round_robin_actions()
        finish.assert_called_once_with(a, defer=False)
        self.assertEqual(s.process_disagg_prefill_transfer_queue(), [a])
        self.assertEqual(a.finished_reason.status_code, 500)
        retry.assert_not_called()

    def test_inflight_failure_uses_native_handler(self):
        s = self.s
        a = self.request("failed")
        a.pending_bootstrap = False
        a.bootstrap_host = "fake"
        a.finished_reason = None
        move([a], s.disagg_prefill_transfer_queue)
        s.handle_inflight_transfer_failure = Mock(
            wraps=s.handle_inflight_transfer_failure
        )
        # The peer failure closes the local producer before source release.
        with patch.dict(
            GLOBALS,
            poll_and_all_reduce_transfer_release=lambda *args: (
                ["failed"],
                frozenset(),
            ),
        ):
            self.assertEqual(s.process_disagg_prefill_transfer_queue(), [a])
        s.handle_inflight_transfer_failure.assert_called_once_with(
            a, requested_abort=False
        )
        a.disagg_kv_sender.abort.assert_called_once()
        self.assertEqual(a.finished_reason.status_code, 500)
        self.assertEqual(s.outputs, [a])
        self.assertFalse(s.disagg_prefill_transfer_queue)


if __name__ == "__main__":
    unittest.main(verbosity=2)
