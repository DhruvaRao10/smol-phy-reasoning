# smol-phy-reasoning

### This is an attempt at building a smol LM capable of graduate and above level of reasoning in Physics


**Work in progress. The code is on the branches below, not on master.**

| Branch | What's there |
|---|---|
| [dinov2-integration](https://github.com/DhruvaRao10/smol-phy-reasoning/tree/dinov2-integration) | **Start here.** data pipeline, evals, fine-tuning results, early vision model code |
| [data-pipelines](https://github.com/DhruvaRao10/smol-phy-reasoning/tree/data-pipelines) | Dataset building and early GRPO notebook |
| [eval](https://github.com/DhruvaRao10/smol-phy-reasoning/tree/eval) | First Qwen3-0.6B evaluations |



# Instruct Models

ojus1/Qwen3-0.6B-Instruct




# Datasets 
IUTVanguard/PhysicsEval : https://huggingface.co/datasets/IUTVanguard/PhysicsEval

unsloth/OpenMathReasoning-mini : https://huggingface.co/datasets/unsloth/OpenMathReasoning-mini


# Evaluation Model Providers
  Annanas : https://anannas.ai/models 

  Openrouter : https://openrouter.ai/models


# Acknowledgements

This project makes extensive use of the optimized training resources provided by Unsloth and inspired by their training guide
[https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo]



Tweaking the existing implementations of BLIP-2 in transformers 
[https://github.com/huggingface/transformers]

