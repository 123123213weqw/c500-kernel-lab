"""Opt-in, target-only Gemma RMSNorm prefill provider for the tested C500 ABI."""

from collections import Counter
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import re

WIDTH = 5120
EPSILON = 1e-6
MIN_ROWS, MAX_ROWS = 256, 4096
LAYER = re.compile(r"language_model\.model\.layers\.([0-9]+)\.(input_layernorm|post_attention_layernorm)")
PIN = {
    "vllm.model_executor.model_loader.base_loader":
        "a7e925f232ad3eebbee7ab37d3aba724c24465c3078da29489da0438664c6b08",
    "vllm.model_executor.models.qwen3_5":
        "d5fa8f7c99c5cac89bfb0c0288bab58c846ee27b9733178bf957ca44b9d1392d",
    "vllm.model_executor.models.qwen3_next":
        "5aeac6c81bfa7c680e517106aecb7741a0a4e90fa52de77f0be1eadebc7516fa",
    "vllm.model_executor.layers.layernorm":
        "3460eba01758849027bb59b8592626406e33ab25b23d2def729bb0ec42afce67",
    "vllm.ir.ops.layernorm":
        "65d33dcb96404ddde273acf84ef901151a8155a2cffc144bdd0c49fe1d576a22",
    "vllm_metax.registry.custom_ops.layernorm":
        "26286822718ecdc43a4dc6c959f7f6cd04b6f5575f77be3c9377b4d6a751a3a9",
}
_routes = Counter()
_wave_routes = Counter()
_attached = 0
_mode = None


def triton_kernel():
    global tl
    from vllm.triton_utils import tl, triton

    @triton.jit
    def apply(X, R, W, OUT, R_OUT, EPSILON: tl.constexpr, HAS_RES: tl.constexpr,
              H: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK)
        mask = col < H
        i = row * H + col
        t = tl.load(X + i, mask=mask, other=0).to(tl.float32)
        if HAS_RES:
            t = t + tl.load(R + i, mask=mask, other=0).to(tl.float32)
            tl.store(R_OUT + i, t.to(tl.bfloat16), mask=mask)
        var = tl.sum(t * t, axis=0) / H
        rstd = tl.rsqrt(var + EPSILON)
        w = tl.load(W + col, mask=mask, other=0).to(tl.float32)
        y = (t * rstd) * (w + 1.0)
        tl.store(OUT + i, y.to(tl.bfloat16), mask=mask)

    return apply


def select_target_names(named_modules):
    found = {}
    for name, obj in named_modules:
        match = LAYER.fullmatch(name)
        if match:
            found[int(match[1]), match[2]] = obj
    expected = {(i, site) for i in range(64)
                for site in ("input_layernorm", "post_attention_layernorm")}
    if set(found) != expected or len({id(x) for x in found.values()}) != 128:
        raise RuntimeError("unqualified target Gemma RMSNorm inventory")
    return found


def shape_eligible(shape, max_decode_rows):
    return (len(shape) == 2 and shape[1] == WIDTH
            and max(max_decode_rows + 1, MIN_ROWS) <= shape[0] <= MAX_ROWS)


def decode_budget_eligible(mode, budget, max_num_seqs):
    # AR (0) and K9 are separate wave-only trials. The largest configured
    # decode graph must still stay below the prefill dispatch threshold.
    supported = (0, 8, 9) if mode == "wave" else (8,)
    return budget in supported and 0 < max_num_seqs * (1 + budget) < MIN_ROWS


def snapshot():
    return {"target_modules": _attached, "routed_by_tokens": dict(_routes),
            "wave_by_tokens": dict(_wave_routes), "mode": _mode}


def attach(model, cfg, model_cfg, mode="1"):
    global _attached, _mode
    import torch
    from vllm.platforms import current_platform
    if mode not in ("1", "exact", "wave"):
        raise ValueError("unknown Gemma prefill mode")
    if (model.__class__.__name__ != "Qwen3_5ForConditionalGeneration"
            or model_cfg.dtype != torch.bfloat16
            or not current_platform.is_out_of_tree()
            or torch.cuda.device_count() != 1 or "C500" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("Gemma prefill adapter requires the tested Qwen/C500 route")
    for name, digest in PIN.items():
        m = import_module(name)
        if sha256(Path(m.__file__).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"untested Gemma prefill adapter ABI: {name}")
    scheduler = cfg.scheduler_config
    budget = cfg.speculative_config.num_speculative_tokens if cfg.speculative_config else 0
    max_decode_rows = scheduler.max_num_seqs * (1 + budget)
    if (not decode_budget_eligible(mode, budget, scheduler.max_num_seqs)
            or scheduler.async_scheduling
            or cfg.compilation_config.cudagraph_mode.name != "FULL_DECODE_ONLY"):
        raise RuntimeError("Gemma prefill opt-in is scoped to pinned Decode Graph budgets")
    modules = select_target_names(model.named_modules())
    expected_type = import_module("vllm_metax.registry.custom_ops.layernorm").MacaGemmaRMSNorm
    if (any(type(m) is not expected_type or m.weight.shape != (WIDTH,)
            or m.weight.dtype != torch.bfloat16 or m.variance_epsilon != EPSILON
            for m in modules.values())):
        raise RuntimeError("unexpected target norm type, dtype, weight or epsilon")

    if mode in ("exact", "wave"):
        from c500_gemma_exact import provider
        backend = provider(torch)
        if mode == "wave":
            from c500_gemma_wave import provider as wave_provider
            base_backend = backend
            wave = wave_provider(torch)

            def backend(x, residual, weight, eps):
                operands=(x,weight) if residual is None else (x,residual,weight)
                if x.shape[0] < 512 or any(t.data_ptr()%8 for t in operands):
                    return base_backend(x,residual,weight,eps)
                out = wave(x,residual,weight,eps)
                _wave_routes[x.shape[0]] += 1
                return out
    else:
        core = triton_kernel()

        def backend(x, residual, weight, eps):
            rows = x.shape[0]
            y = torch.empty_like(x)
            r = torch.empty_like(x) if residual is not None else None
            core[(rows,)](x,residual if residual is not None else x,weight,y,
                          r if r is not None else y,eps,residual is not None,
                          WIDTH,8192,num_warps=4,enable_fp_fusion=False)
            return y,r

    def wrap(mod, base):
        def forward(x, residual=None):
            if (not shape_eligible(x.shape,max_decode_rows) or x.dtype != torch.bfloat16
                    or x.device.type != "cuda" or x.device != mod.weight.device
                    or not x.is_contiguous() or not mod.weight.is_contiguous()
                    or torch.cuda.is_current_stream_capturing()
                    or (residual is not None and (residual.shape != x.shape
                        or residual.device != x.device or residual.dtype != x.dtype
                        or not residual.is_contiguous()))):
                return base(x,residual)
            rows = x.shape[0]
            y,r = backend(x,residual,mod.weight,EPSILON)
            if not _routes:
                print(f"C500_GEMMA_PREFILL active first_rows={rows} mode={mode}",flush=True)
            _routes[rows] += 1
            return (y,r) if r is not None else y
        return forward

    # Correct non-routed behavior must still use the bound, original vLLM method.
    for mod in modules.values():
        mod.forward = wrap(mod,mod.forward)
    _attached = len(modules)
    _mode = mode
    print(f"C500_GEMMA_PREFILL attached target_modules={_attached} mode={mode}",flush=True)
