"""CPU contracts for the opt-in K3 fused o_proj and qkv_proj adapters (no CUDA
smoke test)."""

import itertools
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

# Keep optional CUDA/JIT dependencies out of these CPU adapter tests.
jit_utils = ModuleType("sglang.kernels.jit.utils")
jit_utils.cache_once = lambda function: function
jit_utils.empty_sentinel = Mock()
jit_utils.load_jit = Mock()
jit_utils.make_cpp_args = Mock()
previous_jit_utils = sys.modules.get(jit_utils.__name__)
sys.modules[jit_utils.__name__] = jit_utils
try:
    from sglang.kernels.ops.communication import gemm_rs_prefix_add as ops
finally:
    # Restore only this dependency; keep imported Torch/SGLang modules cached.
    if previous_jit_utils is None:
        sys.modules.pop(jit_utils.__name__)
    else:
        sys.modules[jit_utils.__name__] = previous_jit_utils
from sglang.srt.layers.communication import k3_sp_gemm_fusion as fusion
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

SM100_OPS = (
    "sm100_device_uuid",
    "sm100_check_peer_access",
    "sm100_resident_cluster_capacity",
    "sm100_gemm_rs_prefix_add_pull",
    "sm100_gemm_rs_prefix_add_push",
)
PULL = ops.DispatchConfig("pull", ops.KernelConfig(256, 128, 2), "common")
PUSH = ops.DispatchConfig("push", ops.KernelConfig(128, 128, 2), "common")


class Tensor:
    """Tensor metadata without allocating the production-sized CUDA buffers."""

    addresses = itertools.count(0x100000000, 0x100000000)

    def __init__(self, shape, *, dtype=torch.bfloat16, device="cuda:0", ptr=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.contiguous = True
        self.ptr = next(self.addresses) if ptr is None else ptr
        self.writes = []

    def new_zeros(self, *shape):
        return Tensor(shape, dtype=self.dtype, device=self.device)

    def __setitem__(self, rows, value):
        self.writes.append((rows, value))

    def is_contiguous(self):
        return self.contiguous

    def data_ptr(self):
        return self.ptr

    def __getitem__(self, rows):
        start, stop, step = rows.indices(self.shape[0])
        assert step == 1
        return Tensor(
            (stop - start,) + self.shape[1:],
            dtype=self.dtype,
            device=self.device,
            ptr=self.ptr + start * self.shape[1] * 2,
        )


@pytest.fixture
def group():
    return SimpleNamespace(
        rank_in_group=1,
        world_size=4,
        device=torch.device("cuda:0"),
        cpu_group=object(),
    )


@pytest.fixture
def dispatch_table():
    # The checked-in GB300 table stays the policy source in these tests.
    return ops.load_dispatch_table(4, 7168, "NVIDIA_GB300")


@pytest.fixture
def runtime(monkeypatch):
    stream = SimpleNamespace(synchronize=Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: stream)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "NVIDIA GB300")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "zeros", lambda shape, **kwargs: Tensor(shape))
    monkeypatch.setattr(torch, "empty", lambda shape, **kwargs: Tensor(shape))
    mega_ops = SimpleNamespace(**{name: Mock() for name in SM100_OPS})
    monkeypatch.setattr(torch, "ops", SimpleNamespace(mega_ops=mega_ops))
    monkeypatch.setitem(sys.modules, "mega_ops", ModuleType("mega_ops"))
    monkeypatch.setattr(
        fusion,
        "get_exec",
        lambda: SimpleNamespace(
            overlap=SimpleNamespace(
                enable_two_batch_overlap=False, enable_single_batch_overlap=False
            ),
            graph=SimpleNamespace(enable_torch_compile=False),
        ),
    )
    monkeypatch.setattr(
        fusion, "get_lora", lambda: SimpleNamespace(enable_lora=False, lora_paths=None)
    )
    monkeypatch.setattr(fusion, "get_forward", lambda: SimpleNamespace(sp_active=False))
    return stream


@pytest.fixture
def o_proj(monkeypatch, group):
    # Import the precise supported types without importing GPU linear backends.
    linear_module = ModuleType("sglang.srt.layers.linear")
    unquant_module = ModuleType("sglang.srt.layers.quantization.unquant")

    class RowParallelLinear:
        pass

    class UnquantizedLinearMethod:
        pass

    linear_module.RowParallelLinear = RowParallelLinear
    unquant_module.UnquantizedLinearMethod = UnquantizedLinearMethod
    monkeypatch.setitem(sys.modules, linear_module.__name__, linear_module)
    monkeypatch.setitem(sys.modules, unquant_module.__name__, unquant_module)
    o_proj = RowParallelLinear()
    o_proj.quant_method = UnquantizedLinearMethod()
    o_proj.input_is_parallel = True
    o_proj.skip_bias_add = False
    o_proj.bias = None
    o_proj.scheme = None
    o_proj.use_decode_attn_tp = False
    o_proj.tp_group = group
    o_proj.output_size = 7168
    o_proj.weight = Tensor((7168, 3072))
    return o_proj


class FakeOperator:
    def __init__(self, *args, reserved_sms=0):
        self.args = args
        self.reserved_sms = reserved_sms
        self.layout = SimpleNamespace(max_m=args[3])
        self.prepare = Mock()
        self.calls = []

    def __call__(self, input, weight, prefix, output, dispatch):
        self.calls.append((input, weight, prefix, output, dispatch))
        return output


@pytest.fixture
def manager(group, dispatch_table, runtime, monkeypatch):
    monkeypatch.setattr(ops, "GemmRSPrefixAdd", FakeOperator)
    manager = fusion.K3SPGemmFusionManager(group, dispatch_table, 7168)
    manager.prepare(16384)
    return manager


def deferred(rows, k=3072):
    return SimpleNamespace(projection_input=Tensor((rows, k)))


def fused(manager, o_proj, rows, residual=None, k=3072):
    return manager.run_fused_output_projection(
        o_proj, deferred(rows, k), residual, None
    )


def test_manager_creation_needs_only_registered_ops(group, runtime):
    manager = fusion.create_gemm_fusion_manager(group, 7168)
    assert manager is not None
    assert manager.gemm_rs_operator is None


def test_missing_package_keeps_native(group, runtime, monkeypatch, caplog):
    # A None entry makes ``import mega_ops`` raise ImportError.
    monkeypatch.setitem(sys.modules, "mega_ops", None)
    assert fusion.create_gemm_fusion_manager(group, 7168) is None
    assert "cannot import mega_ops" in caplog.text


def test_b300_tp8_table_enables_pull_from_8k(group, runtime, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "NVIDIA B300 SXM6 AC")
    group.world_size = 8
    manager = fusion.create_gemm_fusion_manager(group, 7168)
    assert manager is not None
    assert manager.dispatch_table.k == 1536
    baseline = ops.DispatchConfig("baseline")
    assert manager.dispatch_table.configs == {
        512: baseline,
        1024: baseline,
        2048: baseline,
        4096: baseline,
        8192: PULL,
        12288: PULL,
        16384: PULL,
    }


def test_missing_ops_or_table_keeps_native(group, runtime, caplog):
    del torch.ops.mega_ops.sm100_gemm_rs_prefix_add_push
    assert fusion.create_gemm_fusion_manager(group, 7168) is None
    assert "missing: sm100_gemm_rs_prefix_add_push" in caplog.text
    torch.ops.mega_ops.sm100_gemm_rs_prefix_add_push = Mock()
    group.world_size = 2
    assert fusion.create_gemm_fusion_manager(group, 7168) is None
    assert "has no table for TP2" in caplog.text


@pytest.mark.parametrize("regime", ["tbo", "sbo", "lora", "compile"])
def test_unsupported_execution_regimes_disable_fusion_at_initialization(
    group, runtime, monkeypatch, caplog, regime
):
    execution = SimpleNamespace(
        overlap=SimpleNamespace(
            enable_two_batch_overlap=regime == "tbo",
            enable_single_batch_overlap=regime == "sbo",
        ),
        graph=SimpleNamespace(enable_torch_compile=regime == "compile"),
    )
    monkeypatch.setattr(fusion, "get_exec", lambda: execution)
    monkeypatch.setattr(
        fusion,
        "get_lora",
        lambda: SimpleNamespace(enable_lora=regime == "lora", lora_paths=None),
    )
    assert fusion.create_gemm_fusion_manager(group, 7168) is None
    assert "unsupported execution configuration" in caplog.text


def test_prepare_sizes_workspace_for_shapes_under_service_ceiling(
    group, dispatch_table, runtime, monkeypatch
):
    monkeypatch.setattr(ops, "GemmRSPrefixAdd", FakeOperator)
    manager = fusion.K3SPGemmFusionManager(group, dispatch_table, 7168)
    manager.prepare(13000)
    operator = manager.gemm_rs_operator
    assert operator.args[:5] == (group.cpu_group, 1, 4, 12288, 7168)
    assert operator.args[6] == {PULL.kernel}
    # SGLANG_K3_GEMM_RESERVED_SMS defaults to a two-SM residency margin.
    assert operator.reserved_sms == 2
    assert [call.args for call in operator.prepare.call_args_list] == [
        (8192, 3072, PULL),
        (12288, 3072, PULL),
    ]
    assert manager.zero_prefix_buffer.shape == (3072, 7168)
    runtime.synchronize.assert_called_once_with()


def test_prepare_below_fused_envelope_allocates_nothing(
    group, dispatch_table, runtime, monkeypatch
):
    constructor = Mock()
    monkeypatch.setattr(ops, "GemmRSPrefixAdd", constructor)
    manager = fusion.K3SPGemmFusionManager(group, dispatch_table, 7168)
    manager.prepare(4096)
    constructor.assert_not_called()
    assert manager.gemm_rs_operator is None


@pytest.mark.parametrize("has_residual", [False, True])
def test_fused_projection_writes_this_rank_s_shard_with_the_prefix(
    manager, o_proj, has_residual
):
    residual = Tensor((2048, 7168)) if has_residual else None
    projection = deferred(8192)
    output = manager.run_fused_output_projection(o_proj, projection, residual, None)
    assert output.shape == (2048, 7168)
    [(input, weight, prefix, call_output, dispatch)] = manager.gemm_rs_operator.calls
    assert input is projection.projection_input
    assert weight is o_proj.weight
    if residual is None:
        # A block-write layer restarts the running residual empty.
        assert prefix.shape == (2048, 7168)
        assert prefix.data_ptr() == manager.zero_prefix_buffer.data_ptr()
    else:
        assert prefix is residual
    assert call_output is output
    assert dispatch == PULL


def test_full_batch_residual_slices_to_this_rank_s_shard(manager, o_proj):
    # Layer 1 (after dense Layer 0) and PP>=2 / EAGLE3 / DFLASH hand over the
    # full [M, H] residual; the fused kernel consumes this rank's local slice.
    residual = Tensor((8192, 7168))
    output = fused(manager, o_proj, 8192, residual=residual)
    assert output.shape == (2048, 7168)
    [(_, _, prefix, call_output, _)] = manager.gemm_rs_operator.calls
    assert call_output is output
    assert prefix.shape == (2048, 7168)
    assert prefix.data_ptr() == residual[2048:4096].data_ptr()


def test_unexpected_residual_shape_stays_native(manager, o_proj):
    assert fused(manager, o_proj, 8192, residual=Tensor((1024, 7168))) is None
    assert manager.gemm_rs_operator.calls == []


def test_consecutive_layers_keep_separate_model_outputs(manager, o_proj):
    outputs = [fused(manager, o_proj, 8192) for _ in range(2)]
    assert outputs[0].data_ptr() != outputs[1].data_ptr()
    assert len(manager.gemm_rs_operator.calls) == 2


@pytest.mark.parametrize("m", [8, 512, 1024, 2048, 4096, 6000, 8188])
def test_baseline_disabled_and_small_shapes_stay_native(manager, o_proj, m):
    # 6000 and 8188 floor onto GB300's disabled 4K push bucket.
    assert fused(manager, o_proj, m) is None
    assert manager.gemm_rs_operator.calls == []
    assert len(manager.gemm_rs_operator.prepare.call_args_list) == 3


@pytest.mark.parametrize("m,bucket", [(8196, 8192), (13280, 12288), (16384, 16384)])
def test_unbucketed_m_fuses_with_floor_bucket_prepared_once(manager, o_proj, m, bucket):
    operator = manager.gemm_rs_operator
    eager_prepares = len(operator.prepare.call_args_list)
    for _ in range(2):
        assert fused(manager, o_proj, m).shape == (m // 4, 7168)
    dispatch = manager.dispatch_table.configs[bucket]
    assert [call[4] for call in operator.calls] == [dispatch, dispatch]
    lazy = operator.prepare.call_args_list[eager_prepares:]
    if m == bucket:
        assert lazy == []
    else:
        assert [call.args for call in lazy] == [(m, 3072, dispatch)]


def test_capture_never_prepares_lazily(manager, o_proj, monkeypatch):
    operator = manager.gemm_rs_operator
    eager_prepares = len(operator.prepare.call_args_list)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert fused(manager, o_proj, 13280) is None
    # A bucket size is prepared up front, so a capture still fuses it.
    assert fused(manager, o_proj, 12288) is not None
    assert len(operator.prepare.call_args_list) == eager_prepares
    assert len(operator.calls) == 1


def test_rows_beyond_the_workspace_stay_native(manager, o_proj):
    # The 16384 bucket's config floors onto larger M, which the workspace
    # sized for 16384 rows cannot hold.
    operator = manager.gemm_rs_operator
    eager_prepares = len(operator.prepare.call_args_list)
    assert fused(manager, o_proj, 20480) is None
    assert len(operator.prepare.call_args_list) == eager_prepares
    assert operator.calls == []


def test_unprepared_manager_stays_native(group, dispatch_table, runtime, o_proj):
    manager = fusion.K3SPGemmFusionManager(group, dispatch_table, 7168)
    assert fused(manager, o_proj, 8192) is None


def test_rows_off_the_rank_blocks_and_other_k_stay_native(manager, o_proj):
    # The reduce-scatter hands each rank one equal rank-major block.
    assert fused(manager, o_proj, 8194) is None
    assert fused(manager, o_proj, 8192, k=4096) is None
    assert manager.gemm_rs_operator.calls == []


def test_supported_o_proj(manager, o_proj):
    assert manager.supports(o_proj)


@pytest.mark.parametrize(
    "name,value",
    [
        ("input_is_parallel", False),
        ("skip_bias_add", True),
        ("bias", object()),
        ("scheme", object()),
        ("tp_group", SimpleNamespace(rank_in_group=1, world_size=8)),
        ("output_size", 4096),
        ("quant_method", object()),
        ("weight", Tensor((7168, 3072), dtype=torch.float32)),
        ("weight", Tensor((7168, 1536))),
    ],
)
def test_extra_linear_semantics_are_unsupported(manager, o_proj, name, value):
    setattr(o_proj, name, value)
    assert not manager.supports(o_proj)


def test_custom_unquantized_method_subclass_is_unsupported(manager, o_proj):
    class ScaledMethod(type(o_proj.quant_method)):
        pass

    o_proj.quant_method = ScaledMethod()
    assert not manager.supports(o_proj)


@pytest.mark.parametrize(
    "problem", ["wrong_dtype", "not_contiguous", "prefix_dtype", "prefix_layout"]
)
def test_incompatible_dtype_or_layout_stays_native(manager, o_proj, problem):
    projection = deferred(8192)
    residual = Tensor((2048, 7168))
    if problem == "wrong_dtype":
        projection.projection_input.dtype = torch.float16
    elif problem == "not_contiguous":
        projection.projection_input.contiguous = False
    elif problem == "prefix_dtype":
        residual.dtype = torch.float32
    else:
        residual.contiguous = False
    assert (
        manager.run_fused_output_projection(o_proj, projection, residual, None) is None
    )
    assert manager.gemm_rs_operator.calls == []


def test_megatron_sp_and_decode_attn_tp_stay_native(manager, o_proj, monkeypatch):
    monkeypatch.setattr(fusion, "get_forward", lambda: SimpleNamespace(sp_active=True))
    assert fused(manager, o_proj, 8192) is None
    monkeypatch.setattr(fusion, "get_forward", lambda: SimpleNamespace(sp_active=False))
    o_proj.use_decode_attn_tp = True
    assert fused(manager, o_proj, 8192) is None
    assert manager.gemm_rs_operator.calls == []


def test_launch_failure_propagates(manager, o_proj):
    manager.gemm_rs_operator = Mock(side_effect=RuntimeError("kernel launch failed"))
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        fused(manager, o_proj, 8192)


def test_one_context_prepares_and_runs_both_modes(group, o_proj, runtime, monkeypatch):
    monkeypatch.setattr(ops, "GemmRSPrefixAdd", FakeOperator)
    table = ops.DispatchTable(3072, {4096: PUSH, 8192: PULL})
    manager = fusion.K3SPGemmFusionManager(group, table, 7168)
    manager.prepare(8192)
    operator = manager.gemm_rs_operator
    assert operator.args[6] == {PUSH.kernel, PULL.kernel}
    assert [call.args[2] for call in operator.prepare.call_args_list] == [PUSH, PULL]
    for m in (4096, 8192, 4096):
        assert fused(manager, o_proj, m) is not None
    assert [call[4] for call in operator.calls] == [PUSH, PULL, PUSH]


from sglang.kernels.ops.communication import ag_gemm  # noqa: E402

AG_PULL = ag_gemm.DispatchConfig("pull", ag_gemm.KernelConfig(256, 2))
AG_PULL_128 = ag_gemm.DispatchConfig("pull", ag_gemm.KernelConfig(128, 2))
KDA_N, MLA_N = 6144, 2112


class FakeAgOperator:
    def __init__(
        self, group, rank, world_size, max_m, k, device, configs, reserved_sms=0
    ):
        self.args = (group, rank, world_size, max_m, k, device, configs)
        self.reserved_sms = reserved_sms
        self.layout = SimpleNamespace(max_m=max_m)
        self.world_size = world_size
        self.prepare = Mock()
        self.calls = []

    def local_input_shard(self, m):
        return Tensor((m // self.world_size, 7168))

    def gathered_input(self, m):
        return Tensor((m, 7168))

    def __call__(self, local_input, weight, output, dispatch):
        self.calls.append((local_input, weight, output, dispatch))
        return output


@pytest.fixture
def ag_group(group, runtime, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "NVIDIA B300 SXM6 AC")
    for name in (
        "sm100_ag_gemm_warp_pull_resident_cluster_capacity",
        "sm100_ag_gemm_warp_pull",
    ):
        setattr(torch.ops.mega_ops, name, Mock())
    group.world_size = 8
    return group


@pytest.fixture
def qkv_proj_types(monkeypatch):
    linear_module = ModuleType("sglang.srt.layers.linear")
    unquant_module = ModuleType("sglang.srt.layers.quantization.unquant")

    class MergedColumnParallelLinear:
        pass

    class ReplicatedLinear:
        pass

    class UnquantizedLinearMethod:
        pass

    linear_module.MergedColumnParallelLinear = MergedColumnParallelLinear
    linear_module.ReplicatedLinear = ReplicatedLinear
    unquant_module.UnquantizedLinearMethod = UnquantizedLinearMethod
    monkeypatch.setitem(sys.modules, linear_module.__name__, linear_module)
    monkeypatch.setitem(sys.modules, unquant_module.__name__, unquant_module)

    def make(cls, n):
        proj = cls()
        proj.quant_method = UnquantizedLinearMethod()
        proj.skip_bias_add = False
        proj.bias = None
        proj.scheme = None
        proj.input_size = 7168
        proj.weight = Tensor((n, 7168))
        return proj

    return SimpleNamespace(
        kda=lambda: make(MergedColumnParallelLinear, KDA_N),
        mla=lambda: make(ReplicatedLinear, MLA_N),
        unquantized=UnquantizedLinearMethod,
    )


@pytest.fixture
def ag_manager(ag_group, qkv_proj_types, monkeypatch):
    monkeypatch.setattr(ag_gemm, "AgGemm", FakeAgOperator)
    manager = fusion.create_ag_gemm_fusion_manager(ag_group, 7168)
    kda, mla = qkv_proj_types.kda(), qkv_proj_types.mla()
    assert manager.register(kda) and manager.register(mla)
    manager.prepare(16384)
    return SimpleNamespace(manager=manager, kda=kda, mla=mla)


def test_b300_ag_tables_fuse_kda_from_8k_and_mla_from_2k(ag_manager):
    baseline = ag_gemm.DispatchConfig("baseline")
    tables = ag_manager.manager.dispatch_tables
    assert {m: d for m, d in tables[KDA_N].configs.items()} == {
        512: baseline,
        1024: baseline,
        2048: baseline,
        4096: baseline,
        8192: AG_PULL,
        12288: AG_PULL,
        16384: AG_PULL,
    }
    assert {m: d for m, d in tables[MLA_N].configs.items()} == {
        512: baseline,
        1024: baseline,
        2048: AG_PULL_128,
        4096: AG_PULL_128,
        8192: AG_PULL_128,
        12288: AG_PULL,
        16384: AG_PULL,
    }


def test_ag_prepare_shares_one_arena_across_projections(ag_manager):
    operator = ag_manager.manager.ag_gemm_operator
    assert operator.args[2:5] == (8, 16384, 7168)
    assert operator.args[6] == {AG_PULL.kernel, AG_PULL_128.kernel}
    # SGLANG_K3_GEMM_RESERVED_SMS defaults to a two-SM residency margin.
    assert operator.reserved_sms == 2
    # The order is collective-visible, so it is deterministic on every rank.
    assert [call.args[:2] for call in operator.prepare.call_args_list] == [
        (2048, MLA_N),
        (4096, MLA_N),
        (8192, MLA_N),
        (8192, KDA_N),
        (12288, MLA_N),
        (12288, KDA_N),
        (16384, MLA_N),
        (16384, KDA_N),
    ]


def test_ag_dispatch_is_decided_by_the_consuming_projection(ag_manager):
    manager, kda, mla = ag_manager.manager, ag_manager.kda, ag_manager.mla
    assert manager.local_input_shard(mla, 512).shape == (512, 7168)
    assert manager.local_input_shard(kda, 512) is None
    assert manager.local_input_shard(kda, 1024).shape == (1024, 7168)
    assert manager.local_input_shard(mla, 128) is None


def test_ag_unbucketed_m_prepares_its_floor_bucket_once(ag_manager):
    manager, kda = ag_manager.manager, ag_manager.kda
    operator = manager.ag_gemm_operator
    eager_prepares = len(operator.prepare.call_args_list)
    for _ in range(2):
        assert manager.local_input_shard(kda, 1250) is not None
    lazy = operator.prepare.call_args_list[eager_prepares:]
    assert [call.args for call in lazy] == [(10000, KDA_N, AG_PULL)]


def test_ag_m_beyond_the_arena_or_during_capture_stays_native(ag_manager, monkeypatch):
    manager, kda = ag_manager.manager, ag_manager.kda
    assert manager.local_input_shard(kda, 2049) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert manager.local_input_shard(kda, 1250) is None
    # Bucket sizes are prepared up front, so a capture still fuses them.
    assert manager.local_input_shard(kda, 1024) is not None


def test_ag_megatron_sp_stays_native(ag_manager, monkeypatch):
    monkeypatch.setattr(fusion, "get_forward", lambda: SimpleNamespace(sp_active=True))
    assert ag_manager.manager.local_input_shard(ag_manager.kda, 1024) is None


def test_ag_fused_call_returns_projection_and_gathered_rows(ag_manager):
    manager, mla = ag_manager.manager, ag_manager.mla
    slot = manager.local_input_shard(mla, 1024)
    fused = manager.fused_qkv_proj(mla, slot)
    [(local_input, weight, output, dispatch)] = manager.ag_gemm_operator.calls
    assert local_input is slot and weight is mla.weight and dispatch == AG_PULL_128
    assert fused.output is output and output.shape == (8192, MLA_N)
    assert fused.hidden_states.shape == (8192, 7168)


def test_unprepared_ag_manager_stays_native(ag_group, qkv_proj_types):
    manager = fusion.K3SPAgGemmFusionManager(ag_group, 7168)
    kda = qkv_proj_types.kda()
    assert manager.register(kda)
    assert manager.local_input_shard(kda, 1024) is None


@pytest.mark.parametrize(
    "name,value",
    [
        ("skip_bias_add", True),
        ("bias", object()),
        ("scheme", object()),
        ("input_size", 4096),
        ("quant_method", object()),
    ],
)
def test_ag_unsupported_projection_is_not_registered(
    ag_group, qkv_proj_types, name, value
):
    manager = fusion.K3SPAgGemmFusionManager(ag_group, 7168)
    kda = qkv_proj_types.kda()
    setattr(kda, name, value)
    assert not manager.register(kda)
    assert manager.dispatch_tables == {}


def test_ag_non_bf16_weight_or_unmeasured_n_is_not_registered(
    ag_group, qkv_proj_types, caplog
):
    manager = fusion.K3SPAgGemmFusionManager(ag_group, 7168)
    kda = qkv_proj_types.kda()
    kda.weight.dtype = torch.float32
    assert not manager.register(kda)
    other = qkv_proj_types.kda()
    other.weight = Tensor((4096, 7168))
    assert not manager.register(other)
    assert not manager.register(other)
    assert caplog.text.count("no table for TP8 N=4096") == 1


def test_qkv_proj_returns_the_fused_rows_only_while_the_gather_holds_them(ag_manager):
    manager, kda = ag_manager.manager, ag_manager.kda
    gather = fusion.FusedAttnInputGather(manager, kda)
    slot = gather.local_input_slot(1024)
    hidden_states = gather.gather(slot)
    try:
        assert fusion.holds_fused_qkv_projection(hidden_states)
        output, bias = manager.try_fused_qkv_proj(hidden_states)
        assert output.shape == (8192, KDA_N) and bias is None
        # A prefix of the same storage still matches.
        trimmed, _ = manager.try_fused_qkv_proj(hidden_states[:8189])
        assert trimmed.shape == (8189, KDA_N)
        assert trimmed.data_ptr() == output.data_ptr()
        # Any other input was not multiplied by the fused kernel.
        other = Tensor((8192, 7168))
        assert manager.try_fused_qkv_proj(other) is None
        assert not fusion.holds_fused_qkv_projection(other)
    finally:
        fusion.clear_fused_qkv_projection()
    assert manager.try_fused_qkv_proj(hidden_states) is None
    assert not fusion.holds_fused_qkv_projection(hidden_states)


from sglang.srt.layers.communication import k3_sp_collective  # noqa: E402
from sglang.srt.layers.layer_boundary import SumGroup, TokenAxis  # noqa: E402


@pytest.fixture
def fusion_state(monkeypatch):
    """get_gemm_fusion_state with fresh caching and the flag and topology given."""
    from sglang.srt import runtime_context
    from sglang.srt.environ import envs

    def initialize(*, flag=True, cp_sharing=False, sp_collective=False):
        monkeypatch.setattr(fusion, "_STATE", None)
        monkeypatch.setattr(fusion, "_STATE_INITIALIZED", False)
        groups = SimpleNamespace(attn_cp_group=object(), attn_tp_group=object())
        parallel = SimpleNamespace(
            enable_cp_tp_group_sharing=cp_sharing, attn_cp_size=8, **vars(groups)
        )
        monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
        monkeypatch.setattr(k3_sp_collective, "enabled", lambda: sp_collective)
        created = Mock(side_effect=lambda group, hidden: SimpleNamespace(group=group))
        monkeypatch.setattr(fusion, "create_gemm_fusion_manager", created)
        monkeypatch.setattr(fusion, "create_ag_gemm_fusion_manager", created)
        with envs.SGLANG_K3_SP_GEMM_FUSION.override(flag):
            state = fusion.get_gemm_fusion_state()
            assert fusion.get_gemm_fusion_state() is state
        return SimpleNamespace(state=state, groups=groups, created=created)

    return initialize


def test_fusion_state_runs_on_the_cp_group_under_prefill_cp(fusion_state):
    # CP-TP group sharing takes precedence: SP-MoE does not exist there.
    run = fusion_state(cp_sharing=True, sp_collective=True)
    assert run.state.group is run.groups.attn_cp_group
    assert run.state.sum_group is SumGroup.ATTN_CP
    assert run.state.token_axis is TokenAxis.ATTN_CP
    assert run.state.gemm_fusion_manager.group is run.groups.attn_cp_group
    assert run.state.ag_gemm_fusion_manager.group is run.groups.attn_cp_group


def test_fusion_state_runs_on_the_attention_tp_group_under_sp(fusion_state):
    run = fusion_state(sp_collective=True)
    assert run.state.group is run.groups.attn_tp_group
    assert run.state.sum_group is SumGroup.ATTN_TP
    assert run.state.token_axis is TokenAxis.ATTN_TP


def test_fusion_state_is_off_without_the_flag_or_a_sharded_topology(
    fusion_state, caplog
):
    assert fusion_state(flag=False, sp_collective=True).state is None
    run = fusion_state()
    assert run.state is None
    run.created.assert_not_called()
    assert "neither the K3 SP collective" in caplog.text


def test_output_projection_fusion_completes_the_state_s_sum(
    manager, o_proj, monkeypatch
):
    state = SimpleNamespace(
        sum_group=SumGroup.ATTN_CP,
        token_axis=TokenAxis.ATTN_CP,
        gemm_fusion_manager=manager,
    )
    monkeypatch.setattr(fusion, "get_gemm_fusion_state", lambda: state)
    projection_fusion = fusion.fused_output_projection(o_proj)
    assert projection_fusion.completes is SumGroup.ATTN_CP
    assert projection_fusion.scatters_over is TokenAxis.ATTN_CP
    assert projection_fusion.run(deferred(8192), None, None).shape == (2048, 7168)
    o_proj.bias = object()
    assert fusion.fused_output_projection(o_proj) is None


def test_prepare_allocates_both_workspaces_in_a_fixed_order(monkeypatch):
    from sglang.srt import runtime_context

    order = []
    state = SimpleNamespace(
        gemm_fusion_manager=SimpleNamespace(prepare=lambda m: order.append(("rs", m))),
        ag_gemm_fusion_manager=SimpleNamespace(
            prepare=lambda m: order.append(("ag", m))
        ),
    )
    monkeypatch.setattr(fusion, "get_gemm_fusion_state", lambda: state)
    monkeypatch.setattr(runtime_context, "max_prefill_buffer_tokens", lambda: 16384)
    fusion.prepare_gemm_fusion()
    # Symmetric allocation is collective, so the order is fixed on every rank.
    assert order == [("rs", 16384), ("ag", 16384)]


def test_gemm_fusion_turns_the_attention_residual_carry_on():
    from sglang.srt.environ import envs

    for attn_res, gemm_fusion in itertools.product((False, True), repeat=2):
        with (
            envs.SGLANG_K3_SP_ATTN_RES.override(attn_res),
            envs.SGLANG_K3_SP_GEMM_FUSION.override(gemm_fusion),
        ):
            assert k3_sp_collective.attn_res_enabled() is (attn_res or gemm_fusion)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
