## CLORec

Official source code for the AAAI 2027 paper: **Closed-Loop LLM-Guided Optimization of Data Augmentation Operators for Sequential Recommendation**.

CLORec uses an LLM as a training-time augmentation controller. It updates data augmentation operator settings using historical settings and validation feedback in a closed loop.

## Requirements

Use Python 3.9 or 3.10. Install PyTorch for your CUDA version, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Data and Pretrained Models

The `data` directory contains the preprocessed `Beauty`, `Home`, `Sports_and_Outdoors`, and `Yelp` datasets. Each line contains a user ID followed by the user's item IDs in chronological order.

To save time, we provide first-stage backbone weights for `SASRec` and `GRU4Rec` in `src/pretrain_model`. The commands below load these weights and run the second stage with CLORec. These are pretrained backbone weights, not final CLORec checkpoints.

The code also implements `FMLP-Rec` and `NextItNet`; their pretrained weights are not included.

## LLM Configuration

Set the following environment variables before running the code. Use an API endpoint compatible with your selected model.

Linux/macOS:

```bash
export CLOREC_LLM_API_KEY="your-api-key"
export CLOREC_LLM_BASE_URL="https://api.openai.com/v1"
```

PowerShell:

```powershell
$env:CLOREC_LLM_API_KEY = "your-api-key"
$env:CLOREC_LLM_BASE_URL = "https://api.openai.com/v1"
```

The current defaults are `--llm_model gpt-4.1` and `--seed 2026`. You can override them on the command line. The existing `--llm_api_key` and `--llm_base_url` arguments are also supported, but environment variables keep keys out of shell history. LLM API calls may incur charges.

The active prompt is `src/prompts/prompt_neo_cot_01.txt`. A structured JSON prompt is also included in `src/prompts`. The LLM response must contain an `operator_parameters` array with seven values in `[0, 1)`.

## Run the Code

Go to the `src` directory first:

```bash
cd src
```

For `SASRec`:

```bash
python main.py --model_name SASRec --data_name Beauty --pretrain_checkpoint_path ./pretrain_model/SASRec-Beauty-1-400.pt
python main.py --model_name SASRec --data_name Home --pretrain_checkpoint_path ./pretrain_model/SASRec-Home-1-400.pt
python main.py --model_name SASRec --data_name Sports_and_Outdoors --pretrain_checkpoint_path ./pretrain_model/SASRec-Sports_and_Outdoors-1-400.pt
python main.py --model_name SASRec --data_name Yelp --pretrain_checkpoint_path ./pretrain_model/SASRec-Yelp-1-400.pt
```

For `GRU4Rec`:

```bash
python main.py --model_name GRU4Rec --data_name Beauty --pretrain_checkpoint_path ./pretrain_model/GRU4Rec-Beauty-1-350.pt --hidden_dropout_prob 0.3
python main.py --model_name GRU4Rec --data_name Home --pretrain_checkpoint_path ./pretrain_model/GRU4Rec-Home-1-350.pt --hidden_dropout_prob 0.3
python main.py --model_name GRU4Rec --data_name Sports_and_Outdoors --pretrain_checkpoint_path ./pretrain_model/GRU4Rec-Sports_and_Outdoors-1-350.pt --hidden_dropout_prob 0.3
python main.py --model_name GRU4Rec --data_name Yelp --pretrain_checkpoint_path ./pretrain_model/GRU4Rec-Yelp-1-350.pt --hidden_dropout_prob 0.3
```

Logs and trained checkpoints are generated locally in `src/output`. Historical experiment logs are not distributed. API keys are redacted from configuration output and logs.

## Evaluate a Checkpoint

Use `--eval_checkpoint_path` to select an existing checkpoint. Match the backbone, dataset, and architecture settings to that checkpoint. For example, the following evaluates the supplied first-stage SASRec model without training or calling the LLM:

```bash
python main.py --do_eval --model_name SASRec --data_name Beauty --eval_checkpoint_path ./pretrain_model/SASRec-Beauty-1-400.pt
```

To evaluate a model trained with CLORec, replace the path with its saved checkpoint in `output`.

## Supplementary Material

The de-anonymized appendix PDF will be added to this repository after final compilation. It is not included in this initial code release.

## Acknowledgement

The implementation builds on [CoSeRec](https://github.com/YChen1993/CoSeRec) and [RecBole](https://github.com/RUCAIBox/RecBole). Thanks for their implementations. Source and data notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Reference

Please cite our paper if you use this code.

```bibtex
@inproceedings{dang2027closed,
  title={Closed-Loop LLM-Guided Optimization of Data Augmentation Operators for Sequential Recommendation},
  author={Dang, Yizhou and Huang, Minhan and Xu, Haoyu and Ma, Lianbo and Zhao, Chuang and Guo, Guibing and Wang, Xingwei and Sun, Zhu},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
