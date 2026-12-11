# Third-Party Notices

## VERL (Volcano Engine Reinforcement Learning for LLMs)

`verl_patch/` contains drop-in modifications built upon [VERL](https://github.com/volcengine/verl)
and its DAPO recipe, retained under the Apache-2.0 License declared by the upstream project.

- Upstream: <https://github.com/volcengine/verl>
- Base revision: `df50d657163636c57579fc8c7015f6de48b746f3`
- License: Apache License 2.0
- Local additions and modifications:
  - Added `verl/trainer/ppo/gradient_mcpo.py` implementing entropy-guided reasoning segmentation, bounded age-filtered FIFO source bank, and signed pair selection.
  - Extended `verl/workers/actor/dp_actor.py` and `verl/workers/config/actor.py` with interior `<think>...</think>` filtering, top-$`k`$ pre-readout semantic-gradient contraction, EMA-centered unit-hypersphere contrastive objectives ($`\mathcal{L}_{\mathrm{c}}`$ and $`\mathcal{L}_{\mathrm{i}}`$), and online hidden-gradient probes.
  - Extended `verl/trainer/ppo/ray_trainer.py`, `verl/trainer/main_ppo.py`, and `verl/utils/reward_score/` with five-domain verifiable reward dispatch and per-benchmark `n_by_data_source` validation sampling.

## Models and Datasets

Pretrained base models (`Qwen3-4B`, `Qwen3-8B`, `DeepSeek-R1-Distill-Qwen-7B`, `Llama-3.1-8B-Instruct`)
and public training/evaluation datasets (`DAPO-Math-17K`, `Code-R1`, `SciKnowEval`, `ToolAlpaca`,
`BeaverTails`, `AMC23`, `AIME24`, `AIME25`, `LiveCodeBench`, `GPQA-Diamond`, `SciBench`, `SafeSciBench`)
are distributed separately by their original authors under their respective licenses.
See [`README.md`](README.md) for links and citations.
