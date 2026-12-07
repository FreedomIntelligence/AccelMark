# 中文快速上手（约 10 分钟）

> **无需极致调参。** 消费级显卡、老卡及国产加速卡（昇腾、天数智芯、摩尔线程等）的诚实默认配置（`Closed` 参考栈）与数据中心旗舰卡同等珍贵。

## 1. 克隆并安装核心依赖

```bash
git clone https://github.com/FreedomIntelligence/AccelMark.git
cd AccelMark
pip install -e .
```

根据你的硬件生态一键创建隔离虚拟环境并安装对应依赖（也可直接在 [提交向导 ↗](https://freedomintelligence.github.io/AccelMark/#/submit) 中点选生成，或在 [Recipe Finder 选型器 ↗](https://freedomintelligence.github.io/AccelMark/#/finder) 直接按场景找最优配置）：

```bash
# 例如 NVIDIA vLLM（支持文本 A–H 与多模态 Suite I 的统一环境，加 --mirror 自动用清华镜像）
bash scripts/setup_env.sh nvidia_vllm_vlm_75a7e4e5 --serve --mirror
source .venv-nvidia_vllm_vlm_75a7e4e5/bin/activate
```

常用 Runner ID：
- **NVIDIA (vLLM / VLM)**：`nvidia_vllm_vlm_75a7e4e5`（`vLLM >= 0.8.5`，支持 2026 新模型与多模态 Suite I）或 `nvidia_vllm_47f5d58e`
- **NVIDIA (SGLang / VLM)**：`nvidia_sglang_vlm_b309c2c5` 或 `nvidia_sglang_c43a8309`
- **华为昇腾 Ascend**：`ascend_vllm_ascend_d4aa9fda`
- **海光 DCU (Hygon)**：`hygon_vllm_dcu_8fd8047e`
- **天数智芯 Iluvatar**：`iluvatar_vllm_ixuca_4d3befc9`
- **摩尔线程 MTT**：`moorethreads_vllm_musa_6607740b`
- **AMD ROCm**：`amd_vllm_rocm_6c18cd8f`
- **Apple Silicon**：`apple_mlx_lm_9546b8b5`
- **外部部署集群 / OpenAI Endpoint（PD 分离 / CPU+GPU 混合 / LMCache）**：`other_openai_endpoint_1ca16e26`（别名 `endpoint` / `dynamo` / `llm-d` / `ktransformers`）

## 2. 中国大陆镜像或本地权重配置

如直连 HuggingFace 较慢，二选一即可：

```bash
# 方式 A：使用国内 HuggingFace 镜像
export HF_ENDPOINT=https://hf-mirror.com
```

或 **方式 B**：在 `configs/models_local.yaml`（已被 `.gitignore` 忽略）中映射本地模型目录：

```yaml
Qwen/Qwen2.5-0.5B-Instruct: /data/models/Qwen2.5-0.5B-Instruct
meta-llama/Meta-Llama-3-8B-Instruct: /data/models/Meta-Llama-3-8B-Instruct
```

## 3. 初始化、运行并提交

```bash
# 10 秒初始化署名与环境预检（不下载模型）
python run.py --init

# 跑最快的 Suite F 2026 新轨（单卡约 10 分钟，自动先过 MMLU 精度门禁）
python run.py --runner auto --suite suite_F --model-track qwen3_06b

# 如需超参搜索（仅修改 configs/runner_configs/ 下的 YAML，不改 runner.py）
python tools/sweep_recipe.py --runner nvidia_vllm_vlm_75a7e4e5 --suite suite_A --model-track qwen3_8b --profile sla --apply

# 校验并预览预计排名（不想用 git 可加 --zip 打包后通过 GitHub Issue 表单上传）
python run.py --submit results/community/<run_dir>
```

> 如果是 **A800-80GB** 等单张大显存卡，也可一键运行完整验证包：
> `bash scripts/run_a800_pack.sh --profile a800-core --mirror --cache-dir /data/hf_cache`

遇到问题请查阅 [中文常见问题 FAQ](faq.md)。
