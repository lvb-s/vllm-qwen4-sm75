# Qwen4 MoE on top of vLLM 2080 Ti Definitive Edition v0.3.1 (build its image first, see README).
ARG BASE_IMAGE=vllm-2080ti:0.3.1
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="vLLM 2080 Ti Definitive Edition + Qwen4 MoE" \
      org.opencontainers.image.source="https://github.com/lvb-s/vllm-qwen4-sm75" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY patches/ /tmp/patches/
COPY serve/vllm_sm75_qwen4.py /tmp/vllm_sm75_qwen4.py
RUN set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    python3 /tmp/patches/patch_qwen4.py "$site"; \
    python3 /tmp/patches/patch_pcie_custom_ar.py "$site"; python3 /tmp/patches/patch_mtp_dtype.py "$site"; \
    python3 /tmp/patches/patch_nvfp4_gemv.py "$site"; python3 /tmp/patches/patch_hc_fused.py "$site"; \
    python3 /tmp/patches/patch_lm_head_nvfp4.py "$site"; python3 /tmp/patches/patch_qsa_nvfp4_kv.py "$site"; \
    python3 /tmp/patches/patch_qsa_sm75_splitk.py "$site"; python3 /tmp/patches/patch_dynsd_skip_sample.py "$site"; \
    install -m 0644 /tmp/vllm_sm75_qwen4.py "$site/vllm_sm75_qwen4.py"; \
    python3 -m compileall -q "$site/vllm/transformers_utils/config.py" \
        "$site/vllm/distributed/device_communicators/custom_all_reduce.py" "$site/vllm_sm75_qwen4.py"; \
    rm -r /tmp/patches /tmp/vllm_sm75_qwen4.py

ENTRYPOINT ["python3", "-m", "vllm_sm75_qwen4"]
