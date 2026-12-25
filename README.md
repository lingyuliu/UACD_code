<div align="center">
<h1>Uncertainty-Aware Consistency Distillation for Few-Step Video Generation
</h1></div>


<div align="center">
    Lingyu Liu<sup>1</sup> &nbsp;&nbsp;|&nbsp;&nbsp;
    Yaxiong Wang<sup>2*</sup> &nbsp;&nbsp;|&nbsp;&nbsp;
    Li Zhu<sup>1*</sup> &nbsp;&nbsp;|&nbsp;&nbsp;
    Zhedong Zheng<sup>3*</sup>
</div>
<div align="center">
     <sup>1</sup> Xi'an Jiaotong University &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    <sup>2</sup> Hefei University of Technology &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    <sup>3</sup> University of Macau
</div>

<div align="center">(* Corresponding authors)</div>

<p align="center">
    <a href="https://arxiv.org/abs/2609.39132">Paper</a> |
    <a href="https://uacd.github.io/UACD/">Project Page</a>
</p>


# :bulb:Abstract

We study few-step video generation, i.e., distilling a multi-step video generator, which typically requires tens of sampling steps, incurring substantial latency and compute, into a few-step student. Consistency distillation is a common recipe, in which a multi-step teacher provides the consistency targets for a few-step student. However, the consistency constraint exhibits varying degrees of local instability across spatiotemporal regions, particularly in regions with substantial temporal variation, e.g., moving foliage shadows or flowing water. We observe that local consistency instability is associated with temporal variation in video content. Motivated by this observation, we propose **Uncertainty-Aware Consistency Distillation** (UACD), which reweights consistency supervision at each spatiotemporal region using a parameter-free measure of local consistency instability. Specifically, we construct two independently perturbed teacher-guided consistency paths, whose student endpoint predictions provide a consensus target; the discrepancy between the student's direct prediction and this target serves as an uncertainty proxy. We then adaptively downweight the consistency penalty in regions with higher uncertainty through an exponential weight, thereby avoiding overly restrictive consistency constraints. To preserve perceptual quality under aggressive step reduction, we integrate feature-space adversarial training with semantic alignment. With parameter-efficient LoRA adaptation of the 50-step Wan model, our method achieves state-of-the-art 4-step generation on VBench 2.0 (0.556 mean score) and is preferred over competing methods in a user study.

![teaser](assets/teaser.jpg)
<p align="center"><i>Local consistency instability correlates with temporal variation, and our discrepancy-based proxy tracks perceptual error without ground-truth access.</i></p>

![method](assets/method.jpg)
<p align="center"><i>Overview of Uncertainty-Aware Consistency Distillation (UACD).</i></p>

![qualitative](assets/qualitative.jpg)
<p align="center"><i>Qualitative comparison with competitive multi-step and distillation methods.</i></p>

# :wrench: Usage

## :rocket: Installation

Run the following instructions to create an Anaconda environment. All experiments are conducted on a single NVIDIA H800 80GB GPU.

```shell
conda create -n uacd python=3.10.0
conda activate uacd
pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate peft safetensors einops timm decord ftfy regex wandb
pip install flash-attn --no-build-isolation
```



## :rocket: Distillation

**Model Initialization**	 [Wan2.1-T2V-1.3B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) is used as the frozen teacher and as the frozen base weights of the student; the student only optimizes LoRA adapters (rank 128) on top of it, while the discriminator heads and the learnable projection heads for semantic alignment are trained from scratch. Download the base model and place it under `Wan2.1-T2V-1.3B-Diffusers/` in the working directory.

#### Training

```shell
bash train.sh
```

## :rocket: Inference
First download the checkpoints from  [Huggingface](https://huggingface.co/lingyuliu/uacd).

```shell
bash inference.sh
```


# BibTeX

```
@inproceedings{liu2027uacd,
  author    = {Liu, Lingyu and Wang, Yaxiong and Zhu, Li and Zheng, Zhedong},
  title     = {Uncertainty-Aware Consistency Distillation for Few-Step Video Generation},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
}
```

# Acknowledgement

This repository borrows code from [DCM](https://github.com/Vchitect/DCM) and [VideoREPA](https://github.com/aHapBean/VideoREPA?tab=readme-ov-file). Thanks for their contributions!
