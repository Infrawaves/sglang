
"""K3.1 DCP8 main KV multicast for eager Prefill. Never use over graph capture."""
import ctypes as ct
from contextvars import ContextVar
import os
import socket
from pathlib import Path
import torch
import torch.distributed as dist
from sglang.srt.runtime_context import get_disagg, get_parallel

_DIM, _TP, _CAP, _GUARD = 576, 8, 327680, 256
_CTX = ContextVar("k31_dcp72_scope",default=None)
_SLAB = None
_FAILED = False
_LAST_MODE = {}
_COUNTS = {}


# Fixed for the worker lifetime. The existing TP8 vote also checks this flag.
_KV_MULTICAST = os.getenv("SGLANG_K31_SHARP_KV", "0") == "1"


def _enabled():
    return _KV_MULTICAST


def need(condition, msg):
    if not condition:
        raise RuntimeError("DCP72 " + msg)


def current():
    return _CTX.get()


def layout(lengths, rank, page):
    need(page in (1,16,32,64,128,256) and 0 <= rank < 8 and 1 <= len(lengths) <= 16
         and min(lengths)>0 and sum(lengths)<=_CAP,"layout")
    desc = []
    total = count = stride = 0
    for n in lengths:
        desc.append((total,count,n,stride))
        total += n
        count += (n+7-rank)//8
        stride += (n+7)//8
    padded = (total+page-1)//page*page
    need(padded <= _CAP, "capacity")
    return desc,total,count,padded


def shape(lengths, total, padded, bits, page):
    return "b%d_r%d_p%d_l%d_i%d_s%d" % (len(lengths), any(n%8 for n in lengths),
            total!=padded, total>=116509, bits, page)


def group_min(ok, pg, device):
    value = (ok.to(torch.int32) if isinstance(ok, torch.Tensor)
             else torch.tensor([int(ok)],device=device,dtype=torch.int32))
    dist.all_reduce(value,op=dist.ReduceOp.MIN,group=pg)
    return int(value.item()) == 1



def _pool_offset(memory, handle, rank):
    if (handle is None or not handle.multicast_ptr or handle.multicast_ptr % 16
            or handle.rank != rank):
        return None
    base = handle.buffer_ptrs[rank]
    if not base:
        return None
    start = memory.data_ptr() - base
    if not 0 <= start <= handle.buffer_size - memory.nbytes or start % 16:
        return None
    return start


class Slab:
    # A distinct allocation, with its own barriers. Never borrow the
    # indexer's multicast workspace, even when the allocator pools both.
    def __init__(self, tx):
        self.device, self.dc, self.pg, self.stream = tx.device, tx.dc, tx.pg, tx.stream
        self.tp = tx.p.attn_tp_group
        self.cpu, self.dcp_cpu = self.tp.cpu_group, self.dc.cpu_group
        self.ready, self.logs = set(), set()
        self.busy = False
        topology = None
        try:
            ranks = tuple(self.tp.ranks)
            if (self.tp.rank_in_group == tx.rank and tuple(self.dc.ranks) == ranks
                    and tuple(dist.get_process_group_ranks(self.cpu)) == ranks
                    and tuple(dist.get_process_group_ranks(self.dcp_cpu)) == ranks):
                topology = (socket.gethostname(), ranks)
        except Exception:
            pass
        peers = self.tp.all_gather_object(topology)
        need(topology is not None and len(peers) == 8 and all(t == topology for t in peers),
             "multicast requires matching local TP and DCP groups")
        err = None
        try:
            from torch.distributed import _symmetric_memory as sm
            need(not getattr(sm, "_is_test_mode", False), "test mode")
            self.lib = ct.CDLL(str(Path(__file__).with_name("libdcp72.so.1")))
            self.send = self.lib.direct62
            self.send.argtypes = [ct.c_void_p]*4 + [ct.c_int]*6 + [ct.c_void_p]
            self.send.restype = ct.c_int
            with torch.inference_mode(False), torch.no_grad():
                self.mem = sm.empty((_CAP*_DIM + 2*_GUARD,), device=self.device, dtype=torch.uint8)
            need(self.mem.device == self.device and self.mem.dtype == torch.uint8
                 and self.mem.nbytes == _CAP*_DIM + 2*_GUARD
                 and self.mem.is_contiguous() and self.mem.data_ptr()%16 == 0, "symmetric storage")
            self.mem.fill_(183)
        except Exception as e:
            err = type(e).__name__
        need(group_min(err is None, self.pg, self.device), "allocation/library failed " + str(err))
        # As in the T indexer, do not retry a failed rendezvous on one rank.
        self.handle = sm.rendezvous(self.mem, self.cpu.group_name)
        try:
            offset = _pool_offset(self.mem, self.handle, tx.rank)
        except Exception:
            offset = None
        offsets = self.tp.all_gather_object(offset)
        need(offset is not None and len(offsets) == 8 and all(o == offset for o in offsets),
             "invalid or nonuniform multicast mapping")
        self.mc = self.handle.multicast_ptr + offset + _GUARD


class Scope:
    def __init__(self, model, fb, hidden, mla_type):
        p=get_parallel()
        self.model, self.fb, self.mla_type = model, fb, mla_type
        self.device, self.stream = hidden.device, torch.cuda.current_stream(hidden.device)
        self.p, self.dc, self.pg = p, p.dcp_group, p.attn_tp_group.device_group
        self.pp, self.rank = p.pp_group.rank_in_group, p.tp_rank
        self.rows = fb.extend_num_tokens
        self.visits, self.completed, self.pending = 0,0,None
        self.mode, self.kind, self.total = 0,"none",0
        self.flags = []

    def __enter__(self):
        need(current() is None, "nested scope")
        self.token = _CTX.set(self)
        return self

    def prepare(self, backend, fb, meta, cache, layer, supported):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.model_executor.runner import get_is_capture_mode
        from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_prefill_graph_scope
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
            is_in_breakable_cuda_graph,
        )
        p, rank, pp = self.p, self.rank, self.pp
        need(pp in (0,1) and p.pp_size==2 and p.tp_size==p.attn_tp_size==p.moe_ep_size==8
             and p.dcp_enabled and p.dcp_size==p.attn_dcp_size==8
             and p.dcp_rank==p.attn_dcp_rank==p.attn_tp_rank==self.pg.rank()==self.dc.rank_in_group==rank
             and self.dc.world_size==self.pg.size()==8 and p.attn_tp_group is p.tp_group
             and tuple(self.dc.ranks)==tuple(p.tp_group.ranks)==tuple(range(8*pp,8*pp+8))
             and p.attn_cp_size==p.attn_dp_size==1 and get_disagg().disaggregation_mode=="prefill"
             and self.device.index==torch.cuda.current_device()
             and torch.cuda.get_device_capability(self.device)==(10,0), "parallel layout")
        need(self.fb is fb and fb.forward_mode==ForwardMode.EXTEND
             and self.rows==fb.global_num_token_non_padded_cpu and 2048<self.rows<=16384
             and self.rows%8==0 and fb.attn_cp_metadata is None
             and not torch.compiler.is_compiling() and not get_is_capture_mode()
             and not torch.cuda.is_current_stream_capturing() and not is_in_prefill_graph_scope()
             and not is_in_breakable_cuda_graph() and not torch.is_grad_enabled()
             and not torch.is_autocast_enabled(), "not eager prefill")
        from sglang.srt.distributed.device_communicators import pynccl_allocator
        from sglang.srt.layers.dcp.layout import dsa_shards_index_k
        from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
            is_in_tc_piecewise_cuda_graph,
        )
        from sglang.srt.runtime_context import get_forward
        if (not supported or not backend._kv64_target or not dsa_shards_index_k()
                or type(fb.batch_size) is not int
                or (self.rows, fb.batch_size) not in ((9888, 1), (16320, 3), (16352, 2))
                or get_forward().sp_active or is_in_tc_piecewise_cuda_graph()
                or pynccl_allocator._active_symmetric_memory_context is not None
                or getattr(fb, "tbo_parent_token_range", None) is not None
                or getattr(fb, "tbo_split_seq_index", None) is not None):
            return False
        sizes = fb.extend_seq_lens_cpu
        lens = fb.seq_lens_cpu
        if (type(sizes) not in (list, tuple) or len(sizes) != fb.batch_size
                or not all(type(v) is int and v > 0 for v in sizes)
                or sum(sizes) != self.rows or fb.input_ids.shape != (self.rows,)
                or lens is None or lens.device.type != "cpu" or not lens.is_contiguous()
                or lens.dtype not in (torch.int32, torch.int64)
                or lens.shape != (fb.batch_size,)):
            return False
        self.lens = tuple(lens.tolist())
        if (not all(n > 0 and n % 8 == 0 for n in self.lens)
                or not 8192 <= sum(self.lens) <= _CAP):
            return False
        self.page = backend.physical_page_size
        rag = meta.ragged_prefill_layout
        if (self.page != 64 or backend.attn_dcp_size != 8 or backend.dcp_size != 1
                or backend.attn_dcp_rank != rank or backend.kv_cache_dim != _DIM
                or backend.kv_lora_rank != 512 or backend.qk_rope_head_dim != 64
                or backend.kv_cache_dtype != torch.float8_e4m3fn
                or backend.dsa_kv_cache_store_fp8 is not False or backend.dsa_index_kpool != 1
                or backend.dsa_prefill_impl != "prims_ts" or backend._prims_ts is None
                or backend._kv_shard_pool is not None or backend.hisparse_coordinator is not None
                or not backend.use_fused_topk or rag is None):
            return False
        need(meta.indexer_seq_lens_cpu is lens and meta.indexer_seq_lens is fb.seq_lens
             and meta.dsa_extend_seq_lens_list is sizes
             and meta.pooled_index_kpool == 1 and meta.kpool_extend_plan is None
             and rag.bounds is meta.indexer_k_start_end and rag.offsets is meta.topk_indices_offset
             and rag.visible is meta.dsa_seqlens_expanded and rag.lengths is meta.cache_seqlens_int32
             and rag.lengths.shape == (fb.batch_size,) and type(fb.seq_lens_sum) is int
             and fb.seq_lens_sum == sum(self.lens), "ragged metadata")
        self.backend, self.meta, self.idx = backend, meta, meta.dcp_local_kv_rows
        self.desc, self.total, count, self.padded = layout(self.lens,rank,self.page)
        self.longest = max(self.lens)
        need(self.idx is not None and self.idx.ndim==1 and self.idx.is_contiguous()
             and self.idx.dtype in (torch.int32,torch.int64)
             and self.idx.device==self.device and self.idx.numel()==count and count>0
             and self.idx.data_ptr()%self.idx.element_size()==0, "local index plan")
        self.ptr, self.bits = self.idx.data_ptr(), self.idx.element_size()*8
        self.kind = shape(self.lens,self.total,self.padded,self.bits,self.page)
        self.kind += "_t%d_e%d" % (self.padded - self.total, self.rows)
        self.cache_dtype, self.physical = cache.dtype, cache.numel()//_DIM
        need(0<self.physical<2**24 and cache.numel()==self.physical*_DIM, "cache rows")
        start,end = ((0,48),(48,93))[pp]
        need((self.model.start_layer,self.model.end_layer)==(start,end), "model partition")
        self.ids = tuple(i for i in range(start,end)
                         if type(self.model.layers[i].self_attn) is self.mla_type)
        expected = tuple(range(3,48,4)) if pp == 0 else (*range(51,92,4),92)
        need(self.ids == expected and layer == self.ids[0], "first MLA layer")
        self.inputs(backend,fb,meta,cache,layer,supported)
        if _SLAB is not None:
            need(_SLAB.dc is self.dc and _SLAB.pg is self.pg and _SLAB.device==self.device
                 and _SLAB.tp is p.attn_tp_group and _SLAB.cpu is p.attn_tp_group.cpu_group
                 and _SLAB.dcp_cpu is self.dc.cpu_group
                 and _SLAB.stream==self.stream and not _SLAB.busy, "workspace ownership")
        return True

    def inputs(self, backend, fb, meta, cache, layer, supported):
        need(supported and self.backend is backend and self.fb is fb and self.meta is meta
             and self.idx is meta.dcp_local_kv_rows and self.idx.data_ptr()==self.ptr
             and self.pending is None and self.completed<len(self.ids)
             and layer==self.ids[self.completed] and cache.is_cuda and cache.is_contiguous()
             and cache.dtype==self.cache_dtype and cache.dtype in (torch.uint8,torch.float8_e4m3fn)
             and cache.device==self.device and cache.data_ptr()%16==0
             and cache.numel()==self.physical*_DIM and backend.physical_page_size==self.page
             and torch.cuda.current_stream(self.device)==self.stream
             and not torch.cuda.is_current_stream_capturing(), "changed cache/stream/MLA order")

    def agree(self, backend, fb, meta, cache, layer, supported):
        global _SLAB
        # Same single fixed-size vote before any rank chooses between
        # native, shadow and multicast. The last lane checks local index
        # bounds; it must be 1 on every sender, even if all are invalid.
        err, mode, lengths, page, bits, valid = None, 0, (), 0, 0, None
        enabled = _enabled()
        try:
            need(not _FAILED, "previous failure")
            if enabled and self.prepare(backend, fb, meta, cache, layer, supported):
                lengths, page, bits = self.lens, self.page, self.bits
                mode = 1 if _SLAB is None or self.kind not in _SLAB.ready else 2
                low, high = torch.aminmax(self.idx)
                valid = (low >= 0) & (high < self.physical)
                self.gpu = torch.tensor(self.desc, dtype=torch.int32, device="cpu").to(
                    self.device, non_blocking=True)
        except Exception as e:
            err, mode = type(e).__name__ + " " + str(e)[:180], -1
        fields = [self.pp, self.rows, mode, int(_SLAB is not None), page, bits,
                  len(lengths), *lengths, *([0]*(3-len(lengths))), int(enabled), 1]
        send = torch.tensor([fields], dtype=torch.int64, device="cpu").to(
            self.device, non_blocking=True)
        if mode > 0:
            send[0,-1].copy_(valid)
        recv=send.new_empty((8,send.shape[1]))
        dist.all_gather_into_tensor(recv,send,group=self.pg)
        votes=recv.tolist()
        # Disable multicast for all TP ranks if a peer has opted out.
        if not all(v[-2] for v in votes):
            mode, phase = 0, "disabled"
        else:
            need(mode>=0 and all(v==fields for v in votes), "TP8 vote/layout/bounds "+str(err))
            phase = "enabled" if mode else "native"
        self.changed = _LAST_MODE.get(self.rows) != phase
        _LAST_MODE[self.rows] = phase
        if self.changed and not mode:
            print("DCP72 %s pp=%d tp=%d rows=%d batch=%d" %
                  (phase, self.pp, self.rank, self.rows, fb.batch_size), flush=True)
        self.mode=mode
        if not mode:
            return
        if _SLAB is None:
            _SLAB=Slab(self)
        self.slab=_SLAB
        self.slab.busy=True
        self.end=_GUARD+self.padded*_DIM
        self.image=self.slab.mem[_GUARD:self.end].view(self.padded,_DIM)

    def gather(self, backend, fb, meta, cache, layer, supported):
        if not self.visits:
            self.agree(backend,fb,meta,cache,layer,supported)
        self.visits+=1
        if not self.mode:
            return None
        self.inputs(backend,fb,meta,cache,layer,supported)
        slab=self.slab
        need(slab is _SLAB and slab.busy and slab.stream == self.stream
             and slab.pg is self.pg and slab.dc is self.dc, "workspace changed")
        shadow=self.mode==1
        if shadow:
            ref=backend.dcp_gather_kv_cache(cache,fb,meta)
            # Initialize the whole logical image and both red zones on the
            # owner stream. Shadow always passes the native result to Prims.
            slab.mem[:self.end+_GUARD].fill_(183)
        slab.handle.barrier()
        rc=slab.send(cache.data_ptr(),self.ptr,self.gpu.data_ptr(),slab.mc,
                     self.bits,len(self.lens),self.longest,self.rank,self.total,self.padded,
                     self.stream.cuda_stream)
        slab.handle.barrier()
        need(rc==0,"CUDA launch status "+str(rc))
        self.pending=layer
        if shadow:
            need(ref.shape==self.image.shape and ref.is_contiguous()
                 and ref.dtype==cache.dtype and ref.device==self.device,"native layout")
            self.flags.append((ref.view(torch.uint8)==self.image).all())
            self.flags.append((slab.mem[:_GUARD]==183).all())
            self.flags.append((slab.mem[self.end:self.end+_GUARD]==183).all())
            return ref
        return self.image.view(cache.dtype)

    def consumed(self, layer, out):
        # Called immediately after Prims-TS has enqueued its read. The next
        # entry barrier is ordered after this stream's work on all eight ranks.
        need(self.pending==layer and torch.cuda.current_stream(self.device)==self.stream
             and torch.is_tensor(out) and out.device==self.device, "incomplete Prims use")
        start=self.slab.mem.data_ptr()
        need(not start<=out.data_ptr()<start+self.slab.mem.numel(),"escaped borrowed KV")
        self.pending=None
        self.completed+=1

    def finish(self):
        if not self.mode:
            return
        need(self.visits==self.completed==12 and self.pending is None
             and torch.cuda.current_stream(self.device)==self.stream,"incomplete forward")
        phase="shadow_ok" if self.mode==1 else "active"
        if self.mode==1:
            need(len(self.flags)==36,"incomplete byte checks")
            need(group_min(torch.stack(self.flags).all(),self.pg,self.device),"byte/guard mismatch")
            self.slab.ready.add(self.kind)
        key=(phase,self.kind,self.rows)
        counter = (phase, self.rows)
        count = _COUNTS[counter] = _COUNTS.get(counter, 0) + 1
        if key not in self.slab.logs or self.changed or (not self.rank and count % 32 == 0):
            self.slab.logs.add(key)
            print("DCP72 %s pp=%d tp=%d rows=%d kind=%s total=%d layers=12 batches=%d" %
                  (phase,self.pp,self.rank,self.rows,self.kind,self.total,count),flush=True)
        self.slab.busy=False

    def __exit__(self, typ, exc, tb):
        global _FAILED
        try:
            if typ is None:
                self.finish()
        except BaseException as error:
            exc=error
            raise
        finally:
            if exc is not None:
                _FAILED=True
                print("DCP72 rejected pp=%d tp=%d rows=%d kind=%s reason=%s" %
                      (self.pp,self.rank,self.rows,self.kind,type(exc).__name__),flush=True)
            _CTX.reset(self.token)
        return False
