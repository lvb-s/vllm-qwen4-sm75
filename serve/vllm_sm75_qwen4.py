# SPDX-License-Identifier: Apache-2.0
"""Serve a Qwen4 MoE NVFP4 checkpoint on SM75 (`python3 -m vllm_sm75_qwen4 <vllm serve args>`).

Same preparation as the fork's Flash Next entry point (`vllm_sm75_flash_next`): NVFP4
layers (routed experts, and dense projections if quantized) are served as weight-only
NVFP4 (Marlin W4A16), since Turing has no FP4 or FP8 tensor cores. Unlike that entry point, the checkpoint's native MTP layer is kept when
`--speculative-config` asks for `"method": "mtp"`, and dropped otherwise to save memory.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import uvloop
from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.entrypoints.common.startup import cli_env_setup
from vllm.entrypoints.launchers.api_server.entry import run_server
from vllm.utils.argparse_utils import FlexibleArgumentParser


def prepare_config(checkpoint: Path, keep_mtp: bool) -> dict:
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    if not keep_mtp:
        text["mtp_num_hidden_layers"] = 0
        text.pop("mtp", None)
    layers = config.get("quantization_config", {}).get("quantized_layers", {})
    experts = [
        info for name, info in layers.items()
        if name.startswith("model.language_model.layers.") and name.endswith(".mlp.experts")
    ]
    if len(experts) != text.get("num_hidden_layers") or any(
        item.get("quant_algo") not in {"NVFP4", "W4A16_NVFP4"} for item in experts
    ):
        raise ValueError("Expected a Qwen4 checkpoint with NVFP4 routed experts in every layer.")
    for item in layers.values():
        if item.get("quant_algo") == "NVFP4":
            item["quant_algo"] = "W4A16_NVFP4"
    return config


def main() -> None:
    cli_env_setup()
    parser = make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args()
    checkpoint = Path(args.model).resolve(strict=True)
    spec = args.speculative_config
    if isinstance(spec, str):
        spec = json.loads(spec)
    keep_mtp = bool(spec) and spec.get("method") == "mtp"
    config = prepare_config(checkpoint, keep_mtp)

    with TemporaryDirectory(prefix="qwen4-sm75-") as directory:
        model = Path(directory)
        for path in checkpoint.iterdir():
            if path.name != "config.json":
                (model / path.name).symlink_to(path)
        (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
        args.model = directory
        args.tokenizer = args.tokenizer or str(checkpoint)
        validate_parsed_serve_args(args)
        uvloop.run(run_server(args))


if __name__ == "__main__":
    main()
