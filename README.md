# RSReason: Remote Sensing Reasoning Segmentation via Rotation-aware Large Vision-Language Model

**Changli Wu<sup>1,2,†</sup>, Yonghan Zheng<sup>1,†</sup>, Jiayi Ji<sup>1</sup>, Xiaoshuai Sun<sup>1</sup>, Tat-Seng Chua<sup>3</sup>, Liujuan Cao<sup>1</sup>**

<sup>1</sup>Xiamen University · <sup>2</sup>Shanghai Innovation Institute · <sup>3</sup>National University of Singapore  
<sup>†</sup>Equal contribution

<div align="center">

[![Demo](https://img.shields.io/badge/Demo-HuggingFace-orange.svg)](https://huggingface.co/spaces/sosppxo/RSReasonNet)

</div>

---

## 📖 Abstract

We introduce **Remote Sensing Reasoning Segmentation (RSReasonSeg)**, which segments targets and generates explanatory answers from implicit, reasoning-centric instructions. The **RSReason** benchmark contains **5,138 image–instruction–answer–mask samples**. Our **RSReasonNet** incorporates **Rotation Awareness Optimization (RAO)** to align mask geometry and orientation through Gaussian representations and Wasserstein distance, without additional inference-time overhead.

## 🛠️ Installation

Create a Python 3.10 environment on Linux with CUDA, then install the dependencies:

```bash
git clone https://github.com/sosppxo/RSReason.git
cd RSReason
conda create -n rsreason python=3.10 -y
conda activate rsreason
pip install -r requirements.txt
pip install deepspeed peft tensorboard tqdm pycocotools matplotlib scikit-image
```

## 📂 Benchmark

RSReason has 1,541 training, 491 validation, and 3,106 test samples.

> The RSReason annotations and model weights are private pending release. If you have access, run `hf auth login` before downloading.

1. From the repository root, download `refs(unc).p` from [RSReason on Hugging Face](https://huggingface.co/datasets/sosppxo/RSReason) for the instructions, answers, and splits.

   ```bash
   hf download sosppxo/RSReason 'refs(unc).p' --repo-type dataset --local-dir ./dataset/rs_refer_seg/rs_reason
   ```

2. From [RRSIS-D](https://github.com/Lsan2401/RMSIN#datasets), download [JPEGImages.zip](https://drive.google.com/file/d/1j-0tri3oTroD4iY4IugK5XuBxWAOwjgc/view?usp=sharing) and [instances.json](https://drive.google.com/file/d/16u61hnDzVqt6pmnIeYsaWdyYpXCdzAq9/view?usp=sharing) ([Baidu mirror](https://pan.baidu.com/s/1yZatV2w_bSXIP9QBv2lCrA?pwd=sjoe), code `sjoe`). Extract the images and copy `rrsisd/instances.json` as shown below. Keep the RSReason `refs(unc).p` from step 1.

```text
dataset/rs_refer_seg/rs_reason/
├── refs(unc).p
├── instances.json
└── images/rrsisd/JPEGImages/
    ├── 05872.jpg
    └── ...
```

Set `--dataset_dir ./dataset`. All splits share the same image directory and use the masks in `instances.json`.

## 📦 Model Weights

Download the [RSReasonNet RAO-w weights](https://huggingface.co/sosppxo/RSReasonNet-RAO-w) for the [SAM 2.1 demo](https://huggingface.co/spaces/sosppxo/RSReasonNet/blob/main/app.py).

```bash
hf download sosppxo/RSReasonNet-RAO-w --local-dir ./RAO-w
```

For training, prepare compatible LLaVA and CLIP weights and place [sam2.1_hiera_large.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) in the repository root. Use `--vision_pretrained` for a different checkpoint path.

## 🚀 Training

Set the model and data paths, then run the following example:

```bash
deepspeed --num_gpus=8 train_ds.py \
  --version /path/to/llava --conv_type llava_llama_2 \
  --vision-tower /path/to/clip --vision_pretrained ./sam2.1_hiera_large.pt \
  --dataset_dir ./dataset --dataset rs_refer_seg --sample_rates 1 \
  --rs_refer_seg_data rs_reason --val_dataset 'rs_reason|unc|val' \
  --exp_name rsreason --rao_loss_weight 1.0
```

## 🔍 Evaluation

Use the DeepSpeed checkpoint saved by `train_ds.py` for `--resume` and evaluate on the test split:

```bash
deepspeed --num_gpus=8 train_ds.py \
  --version /path/to/llava --conv_type llava_llama_2 \
  --vision-tower /path/to/clip --vision_pretrained ./sam2.1_hiera_large.pt \
  --dataset_dir ./dataset --dataset rs_refer_seg --sample_rates 1 \
  --rs_refer_seg_data rs_reason --val_dataset 'rs_reason|unc|test' \
  --resume ./runs/rsreason/ckpt_model --eval_only
```

Use the same backbone, LoRA settings, and GPU count as the checkpoint. Evaluation reports gIoU, cIoU, and Precision@0.5–0.9 (Precision@0.5 corresponds to Acc@50).

## 🖥️ Demo

Try the interactive [RSReasonNet demo](https://huggingface.co/spaces/sosppxo/RSReasonNet) on Hugging Face Spaces.

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@misc{wu_rsreason,
  author = {Changli Wu and Yonghan Zheng and Jiayi Ji and Xiaoshuai Sun and Tat-Seng Chua and Liujuan Cao},
  title = {RSReason: Remote Sensing Reasoning Segmentation via Rotation-aware Large Vision-Language Model}
}
```

