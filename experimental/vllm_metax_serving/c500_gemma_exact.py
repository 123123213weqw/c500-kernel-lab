"""Gemma prefill: keep the framework's FP32 mean/rsqrt, fuse surrounding work."""


def exact_kernels():
    global tl
    from vllm.triton_utils import tl, triton

    @triton.jit
    def prepare(X, R, SQUARE, R_OUT, H: tl.constexpr, TILE: tl.constexpr,
                HAS_RES: tl.constexpr):
        i = tl.program_id(0)*TILE + tl.arange(0,TILE)
        mask = i < H
        row = tl.program_id(1)
        off = row*H+i
        t = tl.load(X+off,mask=mask,other=0).to(tl.float32)
        if HAS_RES:
            t = t + tl.load(R+off,mask=mask,other=0).to(tl.float32)
            tl.store(R_OUT+off,t.to(tl.bfloat16),mask=mask)
        tl.store(SQUARE+off,t*t,mask=mask)

    @triton.jit
    def apply(X, R, W, S, OUT, H: tl.constexpr, TILE: tl.constexpr,
              HAS_RES: tl.constexpr):
        i = tl.program_id(0)*TILE + tl.arange(0,TILE)
        mask = i < H
        row = tl.program_id(1)
        off = row*H+i
        t = tl.load(X+off,mask=mask,other=0).to(tl.float32)
        if HAS_RES:
            t = t + tl.load(R+off,mask=mask,other=0).to(tl.float32)
        w = tl.load(W+i,mask=mask,other=0).to(tl.float32)
        rstd = tl.load(S+row)
        v = (t*rstd)*(w+1.0)
        tl.store(OUT+off,v.to(tl.bfloat16),mask=mask)

    return triton, prepare, apply


def provider(torch):
    triton, prepare, apply = exact_kernels()

    def run(x, residual, weight, epsilon):
        m, width = x.shape
        has_res = residual is not None
        square = torch.empty_like(x,dtype=torch.float32)
        out = torch.empty_like(x)
        residual_out = torch.empty_like(x) if has_res else None
        residual_arg = residual if has_res else x
        grid = (triton.cdiv(width,1024),m)
        prepare[grid](x,residual_arg,square,residual_out if has_res else out,width,1024,has_res,
                      num_warps=4,enable_fp_fusion=False)
        variance = square.mean(dim=-1,keepdim=True)
        rstd = (variance+epsilon).rsqrt()
        apply[grid](x,residual_arg,weight,rstd,out,width,1024,has_res,
                    num_warps=4,enable_fp_fusion=False)
        return out,residual_out

    return run
