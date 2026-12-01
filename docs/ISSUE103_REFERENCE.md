# #103 单卡服务性能 reference：复跑口径

基线与数据：[issue103-c500-qwen38-bf16-ar-v1](../results/reference/issue103-c500-qwen38-bf16-ar-v1/README.md)。
这里测的是 [OpenGrow #103](https://www.gitlink.org.cn/ccf-ai-infra/opengrow/issues/103) 的固定长度 HTTP/SSE 性能矩阵，
不是答题评估，也不是 [#86](https://www.gitlink.org.cn/ccf-ai-infra/opengrow/issues/86) 的投机解码负载。

## 冻结对象

- 单张 64 GiB MetaX C500，Qwen3.8-27B BF16，FP32 GDN 状态。模型 revision、包构建标识及数值口径以 `reference.json` 为准；包版本 `*_components` 按 `.` 拼回原串。
- 原生 vLLM / vLLM‑MetaX 0.28.0，保留原权重、Tokenizer 与 Paged KV/状态处理。无投机解码、量化或外加优化插件。
- `FULL_DECODE_ONLY`，Graph 的 batch capture 样本为 `1,2,4,8,16,32`；混合批或 Prefill 不因此视为已走 Full Graph。
- 仅一台主机的 IPv4 环回 HTTP/SSE、`/v1/completions`，直接传 token IDs。Greedy (`temperature=0`)，请求 seed 冻结；`ignore_eos=true` 强制 256 输出，要求返回 `length`。不是 chat template 或真实 Agent 请求。
- 512/4096 输入 × C1/C8/C32，客户端闭环，每组 120 条计时请求。每组独立预热 `max(C,2)` 条，不计时。三轮均采用 `512/C8 → 4096/C8 → 512/C32 → 4096/C32 → 512/C1 → 4096/C1`。同一输入长度的请求 ID、顺序、种子与输入内容固定。
- 保持 Prefix Cache 开启，但用分轮次、形状、预热/计时阶段的 `cache_salt` 和不同首块输入消除非预期命中，并逐请求校验 `cached_tokens=0`。热前缀／混合流量应该独立测，不能混进这份分母。

## 复跑

1. 确认专用卡闲置、权重 revision 和本机环境相同。按[仓库规则](../AGENTS.md)使用新的隔离运行/缓存目录、同一把 GPU 独占锁，并由安全控制器为**整个服务与客户端进程组**设未来的硬截止。完整矩阵约三小时多，原跑设置五小时硬截止；现有一小时上限的 `tools/launch_bounded.py` 不适用于整矩阵。不得把本脚本直接指向共用服务，也不要变更系统驱动或其他进程。
2. 在锁与截止时间内启动隔离的 vLLM 服务。`${MODEL_PATH}` 为本机已校验模型快照，`${LOCAL_PORT}` 为空闲环回端口；下列参数只定义服务口径，不是独占/超时控制器：

   ```bash
   python3 -m vllm.entrypoints.openai.api_server \
     --model "$MODEL_PATH" --served-model-name qwen27b-ar --host localhost --port "$LOCAL_PORT" \
     --dtype bfloat16 --language-model-only --generation-config vllm \
     --max-model-len 8192 --max-num-batched-tokens 4096 --max-num-seqs 32 \
     --gpu-memory-utilization 0.95 --mamba-ssm-cache-dtype float32 \
     --enable-prefix-caching --no-async-scheduling \
     --enable-prompt-tokens-details --enable-per-request-metrics \
     --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}'
   ```

3. 健康检查通过后运行回放客户端。它只连 IPv4 环回，不启动/停止服务，不接管 GPU 锁。`--out` 必须是不存在的新目录。省略 `--port` 只生成夹具；用 `--fixture` 可读取已冻结的原件。任一方式都校验夹具 SHA-256，哈希不同就停止，不能悄悄换输入。

   ```bash
   python3 benchmarks/issue103_fixed_load.py --model "$MODEL_PATH" \
     --port "$LOCAL_PORT" --out "$RUN_DIR/measured"
   ```

   `--cell r1-p512-c1` 仅供局部调试；正式结果默认跑完整 18 组。保留 `progress.json`、每组请求 JSON、夹具、包版本、服务日志和退出记录；核对是否有设备故障、请求失败、OOM 和残留 GPU 进程。

## 数值与质量如何判

- 总输出 tok/s = 计时组内 120 条的输出 token / 整组墙钟时间。单位用户 Decode tok/s = `sum(输出长度−1) / sum(最后−首个 token 时间)`，**不能**当成多并发整卡吞吐。TTFT、TPOT 来自 SSE 客户端，不把 TTFT 倒算成设备纯 Prefill tok/s。每组 P99 采用最近秩，报告三轮各项指标的中位数。
- 达标请求吞吐 = 同时满足 `TTFT < 5 s` 和 `TPOT < 50 ms` 的请求数 / 整组墙钟时间。另判每轮 P99 是否同时达标。若 #103 后续细化阈值，用冻结数据重新算并写明门槛，不能改写历史测量。
- 用 `cell + request_id + seed + input_sha256` 配对。`output_sha256` 是完整输出 ID 数组的 **无空白 ASCII JSON** 字节的 SHA-256，即 `sha256(json.dumps(ids, separators=(",", ":")).encode("ascii"))`。可判整序列是否完全一致；哈希不同不能推断分叉位置，需用双方的原始 ID 诊断。批次调度本身造成的 AR 跨轮波动单列，不在三个基线轮次里挑“最相似”的一个。
- 哈希和定长压测不是质量门槛。无损声称仍需仓库的 logits、缓存、完整生成与新请求边界检查；允许数值差异的候选另用冻结的 #103 题号、评分器和自然 EOS，与同一 BF16 AR 路径按题核对正确率。当前 reference 不含 230 题分数、混合流量或独立 30 分钟长稳。
