# Welcome to VeOmni

[![GitHub Repo stars](https://img.shields.io/github/stars/ByteDance-Seed/VeOmni)](https://github.com/ByteDance-Seed/VeOmni/stargazers)
[![Paper](https://img.shields.io/badge/Paper-red)](https://arxiv.org/abs/2508.02317)
[![Documentation](https://img.shields.io/badge/Documentation-blue)](https://veomni.readthedocs.io/en/latest/)
[![WeChat](https://img.shields.io/badge/WeChat-green?logo=wechat&amp)](https://raw.githubusercontent.com/ByteDance-Seed/VeOmni/refs/heads/main/docs/assets/wechat.png)


VeOmni is a versatile framework for both single- and multi-modal pre-training and post-training. It empowers users to seamlessly scale models of any modality across various accelerators, offering both flexibility and user-friendliness.


---

```{toctree}
:maxdepth: 1
:caption: Get Started

get_started/installation/install.md
get_started/installation/install_ascend_x86.md
get_started/installation/install_ascend_arm.md
```

```{toctree}
:maxdepth: 1
:caption: Usage


usage/arguments.md
usage/basic_modules.md
usage/multimodal_data_processing.md
usage/data_packing_and_dyn_bsz.md
usage/dit_microbatching.md
usage/low_precision_training.md
usage/support_new_models/guide_and_checklist.md
usage/support_new_models/qwen3_vl_example.md
usage/support_new_models/qwen3_omni_moe_example.md
usage/support_new_models/dit_model_guide.md
usage/checkpoint.md
usage/exact_data_resume.md
usage/checkpoint_scheduler_recipes.md
usage/dpo_producer_contract.md
usage/checkpoint_conversion.md
usage/qwen38_muon.md
usage/trainer.md
usage/agent_workflow.md
usage/hdfs_fuse_patch.md
testing.md
```

```{toctree}
:maxdepth: 1
:caption: Hardware Support

hardware_support/get_started_npu.md
hardware_support/typical_usage.md
hardware_support/npu_variables.md
hardware_support/precision_analysis.md
hardware_support/profiling_analysis.md
hardware_support/AscendDockerUsage/build_a2_docker.md
hardware_support/AscendDockerUsage/build_a3_docker.md
hardware_support/AscendDockerUsage/build_a5_docker.md
hardware_support/AscendDockerUsage/overview.md
hardware_support/AscendDockerUsage/supported_tags.md
hardware_support/FAQ.md
hardware_support/rocm/README.md
hardware_support/mlu/README.md
```

```{toctree}
:maxdepth: 1
:caption: Examples

examples/qwen3.md
examples/qwen3_5.md
examples/qwen4_exp_frozen_ple.md
examples/qwen3_moe.md
examples/qwen3_vl.md
examples/qwen_image_edit.md
examples/qwen3_omni_moe.md
examples/qwen3_omni_offline_av.md
examples/minimax_h3.md
examples/minimax_h3_smoke_test.md
examples/minimax_m3_vl.md
examples/minimax_h3_image.md
examples/hunyuanvideo15.md
examples/wan2.1.md
examples/wan2.1_I2V_1.3B.md
examples/ltx-2.3.md
examples/qwen3_dpo.md
examples/seed_oss.md
examples/kimi_k3.md
```

```{toctree}
:maxdepth: 1
:caption: Key Features

key_features/model_loader.md
key_features/preprocessor_registry.md
key_features/ep_fsdp2.md
key_features/hyper_parallel.md
key_features/extra_parallel.md
key_features/sharded_embedding.md
key_features/ulysses.md
key_features/lora.md
key_features/activation_offload.md
key_features/torch_compile.md
key_features/moe_router_monitor.md
key_features/channel_loss.md
key_features/dcp_async_save.md
key_features/mtp.md

```

```{toctree}
:maxdepth: 1
:caption: SeedOmni

seed_omni/design/architecture.md
seed_omni/design/media.md
seed_omni/usage/training_and_inference.md
seed_omni/usage/data_format.md
seed_omni/usage/adding_a_model.md
seed_omni/usage/hf_layout.md
seed_omni/distributed/per_module_parallelism.md
seed_omni/distributed/sequence_parallel.md
seed_omni/mixins/module_preprocessor.md
seed_omni/mixins/metric_meter.md
seed_omni/mixins/loss_tokens.md
seed_omni/mixins/offline_encoding.md
seed_omni/mixins/configure_optimizer.md
seed_omni/mixins/module_rng_state.md
```

```{toctree}
:maxdepth: 1
:caption: SeedOmni Models

seed_omni/models/cosmos3.md
seed_omni/models/janus.md
seed_omni/models/qwen3.md
seed_omni/models/qwen3_moe.md
seed_omni/models/qwen3omni.md
seed_omni/models/qwen3vl.md
seed_omni/models/bagel.md
seed_omni/models/deepseek_v41_flash.md
```

```{toctree}
:maxdepth: 1
:caption: Design

design/ci_case_scheduling.md
design/op_selection.md
design/module_config.md
design/rank_local_adamw_checkpoint_adapter.md
design/fused_moe_ops.md
design/deepgemm_moe.md
design/local_parallel_state.md
design/selective_expert_cpu_offload.md
design/qwen4_exp_ple_2d_parallelism.md
design/qwen38_ple_fileback_state.md
design/qwen4_gdn_fp32_precision.md
design/verl_topk_distill_integration.md
design/deepseek_v4_context_parallel.md
design/deepseek_v4_indexer_loss.md
```

```{toctree}
:maxdepth: 1
:caption: Transformers v5 Updates

transformers_v5/index.md
```

---

## Citation

If you find VeOmni useful for your research and applications, feel free to give us a star ⭐ or cite us using:

```bibtex
@article{ma2025veomni,
  title={VeOmni: Scaling Any Modality Model Training with Model-Centric Distributed Recipe Zoo},
  author={Ma, Qianli and Zheng, Yaowei and Shi, Zhelun and Zhao, Zhongkai and Jia, Bin and Huang, Ziyue and Lin, Zhiqi and Li, Youjie and Yang, Jiacheng and Peng, Yanghua and others},
  journal={arXiv preprint arXiv:2508.02317},
  year={2025}
}
```

## About [ByteDance Seed Team](https://team.doubao.com/)

<div align="center">
<img src="https://github.com/user-attachments/assets/c42e675e-497c-4508-8bb9-093ad4d1f216" width="100%">
</div>

Founded in 2023, ByteDance Seed Team is dedicated to crafting the industry's most advanced AI foundation models. The team aspires to become a world-class research team and make significant contributions to the advancement of science and society. You can get to know Bytedance Seed better through the following channels👇
<div>
  <a href="https://team.doubao.com/">
    <img src="https://img.shields.io/badge/Website-%231e37ff?style=for-the-badge&logo=bytedance&logoColor=white"></a>
  <a href="https://github.com/user-attachments/assets/469535a8-42f2-4797-acdf-4f7a1d4a0c3e">
    <img src="https://img.shields.io/badge/WeChat-07C160?style=for-the-badge&logo=wechat&logoColor=white"></a>
 <a href="https://www.xiaohongshu.com/user/profile/668e7e15000000000303157d?xsec_token=ABl2-aqekpytY6A8TuxjrwnZskU-6BsMRE_ufQQaSAvjc%3D&xsec_source=pc_search">
    <img src="https://img.shields.io/badge/Xiaohongshu-%23FF2442?style=for-the-badge&logo=xiaohongshu&logoColor=white"></a>
  <a href="https://www.zhihu.com/org/dou-bao-da-mo-xing-tuan-dui/">
    <img src="https://img.shields.io/badge/zhihu-%230084FF?style=for-the-badge&logo=zhihu&logoColor=white"></a>

</div>
