Use Python with uv

Create a repository

Keep code clean and simple. We want it be understanable for beginner to intermediate level

This is a scientific code to explore certain ideas

Provide demostrations and visualization for milestones and important features

Document code in docs/. Documentation is informal, aims to make the project understanable for humans and AI agents

Use the [query notation guide](docs/query-notation.md) when discussing detector variants. It defines localization candidates, localization queries and content queries, and explains how encoder tokens (N), slots per token (K) and decoder queries (Q) relate.

When explaining model architectures or comparing variants, prefer compact text diagrams with arrows showing information flow. Focus on a few key tensors, such as patch hidden states, candidate scores and localization references. Label each with its symbol and shape, define the dimensions once, and use the same layout across variants so changes in branching, sharing and tensor sizes are easy to spot at a glance.

I have 12 GB GPU available on this computer - don't use it by yourself, but prepare a bash scripts with a batch of trainings to run (sequentially). Keep this script extremly simpe and explicit, just a single loop or a sequence of training commands

While it is ok to share some code, separating code for milestones may be beneficial - this is a research project, in this way we don't need to care too much about compatibility with previous milestones.

For training script I prefer something like `python milestone1_train.py milestone1/configs/series1_variantA.yaml` Hydra configs are also ok. It is ok to give more informative names for milestones and variants, but not necessary. The main points are: 1. simple running with `python train_script.py` or `uv run train_script.py` 2. separation of training scripts for milestones, even for series if useful 3. training configs

In conversation, if you refer to a file, always explicitly say the directory too
