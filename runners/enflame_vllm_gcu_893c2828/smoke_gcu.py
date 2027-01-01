"""Hardware smoke (not a benchmark or proof of suite coverage)."""
import argparse
from runner import EnflameVLLMGCURunner
from runners.benchmark_runner import InferenceRequest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--precision", choices=["BF16", "FP16"], default="BF16")
    args = parser.parse_args()
    runner = EnflameVLLMGCURunner()
    runner._precision = args.precision
    runner._enforce_eager = True
    runner._runner_config = {"max_num_seqs": 8, "gpu_memory_utilization": 0.8}
    request = InferenceRequest(prompt="What is 2 plus 2? Answer briefly.")
    parallelism = {
        "tensor_parallel_size": 1, "pipeline_parallel_size": 1,
        "expert_parallel_size": 1, "data_parallel_size": 1,
        "max_tokens": 32, "max_model_len": 2048, "use_async": False,
    }
    print("GCU count:", runner._get_chip_count(), flush=True)
    try:
        runner.load_model(args.model, parallelism)
        batch = runner.inference_fn_offline([request, request])
        assert len(batch) == 2 and all(r.success and r.output_tokens for r in batch)
        print("Offline smoke PASS", [r.output_tokens for r in batch], flush=True)
    finally:
        runner.release_resources()
    parallelism["use_async"] = True
    try:
        runner.load_model(args.model, parallelism)
        result = runner._loop.run_until_complete(runner.inference_fn_streaming(request))
        assert result.success and result.output_tokens and result.first_token_time_ms is not None
        print("Streaming smoke PASS", result.output_tokens, result.first_token_time_ms, flush=True)
    finally:
        runner.release_resources()

if __name__ == "__main__":
    main()
