# PassTorch
## PyTorch Neural Network Password Modeling Tools

PyTorch-based tools to:

1. Train a character-level long short-term memory (LSTM) password model (embedding -> LSTM -> linear) from a list of passwords and save both a full training checkpoint and a compact inference model (vocab + model hparams + weights).
2. Generate top guesses from a trained model or a saved training checkpoint, and write as password with probability.
3. Score a password. Determine if it can be found in the model and the relevant probability.

Last update 2026-03-10 by Jim Taylor

* TODO: Add customizable input character filter (regex?), e.g. to strip out all non-printable ASCII. Maybe use ftfy to fix errors.
* TODO: Add option for segment-level next-token processing (ala PCFG but more segment classes: year? name? verb? noun?)
* TODO: Add a transformer model to train on char-level and segment-level
* TODO: Compare all four models (LSTM char/segment and transformer char/segment)
* TODO: Distill one or more output corpora along with probability (and num guesses as log10(n) for computuing crack time) to use in strength meter

Based on (out-of-date) work from:
> Fast, Lean, and Accurate: Modeling Password Guessability Using Neural Networks.
W. Melicher, Blase Ur, Sean M. Segreti, Saranga Komanduri, Lujo Bauer, Nicolas Christin, Lorrie Faith Cranor. USENIX Security 2016.
https://www.usenix.org/conference/usenixsecurity16/technical-sessions/presentation/melicher
https://github.com/cupslab/neural_network_cracking


## Files

- `train.py`: train a model from a password list
- `generate.py`: generate password guesses from a model
- `score.py`: score a single password, given a model
- `common.py`: shared model/vocab/data helpers
- `requirements.txt`: Python dependencies

## Setup (if using Python virtual environment)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train

```powershell
[.venv\Scripts\Activate.ps1\]
python train.py `
  --train-file "C:\path\to\passwords.txt" `
  --format [list | tsv] `
  --training-checkpoint "<training checkpoint output filename>.pt" `
  --epochs 30 `
  --batch-size 512 `
  --min-len 1 `
  --max-len 30
```
`train.py` builds a character vocabulary from the training data, trains the LSTM model, evaluates on a validation split, and saves the best-scoring model seen during training.

For `--format list`, one password per line.  
For `--format tsv`, (`password<TAB>weight`), where weight is 0 to 1 (real).

Important training inputs and outputs:

- `--train-file`: input password list or weighted TSV
- `--min-len` / `--max-len`: filters passwords by length before training
- `--min-char-freq`: drops very rare characters from the vocabulary and maps them to `<UNK>`
- `--training-checkpoint`: output path for the full resumable training checkpoint
- `*.infer.pt`: compact inference model written alongside the training checkpoint whenever a new best model is found

During training, the script prints progress lines such as:

- `epoch=... train_loss=... val_loss=...`
- `saved training_checkpoint=... inference_model=...`

See PyTorch docs for info about determining training efficiency by monitoring val_loss.

## Generate Guesses

```powershell
[.venv\Scripts\Activate.ps1]
python generate.py `
  --model "<training checkpoint or inference model filename>.pt" `
  --output "top_10000.tsv" `
  --top 10000 `
  --min-len 1 `
  --max-len 30 `
  --top-next 32 `
  --min-next-prob 1e-9
```

`generate.py` performs best-first search over the model's next-token probabilities and emits the highest-probability password guesses that survive the configured pruning rules. If the password doesn't match the token set (character vocubulary) then it fails. 

Generation controls:

- `--model`: training checkpoint or inference model to read
- `--top`: number of guesses to write
- `--top-next`: only expand the top-N next-token candidates at each prefix
- `--min-next-prob`: skip very unlikely next-token branches
- `--min-prob`: skip branches whose cumulative probability falls below this threshold
- `--max-expanded-nodes`: stop generation before the search grows too large

Output format is TSV: `password<TAB>probability`

Progress output may include:

- `expanded_nodes=... queued_nodes=... guesses=...`
- `stopping early at expanded_nodes=...`
- `Wrote guesses=... expanded_nodes=... output=...`

## Score

```powershell
[.venv\Scripts\Activate.ps1]
python score.py `
  --model "<training checkpoint or inference model filename>.pt" `
  --password "correcthorsebatterystaple" `
  --min-len 1 `
  --max-len 30 `
  --top-next 32 `
  --min-next-prob 1e-9
```

`score.py` checks one password against the model and reports whether the password remains reachable under the same pruning rules used by `generate.py`.

Default output includes:

- `password`: the password that was scored
- `membership`: whether the password path is still reachable under the current limits
- `exact_probability`: probability of the exact password, or `0.0` if it contains out-of-vocabulary characters
- `tokenized_probability`: probability after unknown characters are mapped to `<UNK>`
- `membership_reasons`: reasons the password fails membership checks, when applicable
- `oov_chars`: out-of-vocabulary characters found in the password, when applicable

Use `--json` to emit machine-readable output.

## Notes

- Generation uses best-first expansion with configurable pruning (`--top-next`, `--min-next-prob`, `--min-prob`).
- Smaller pruning values are slower but can improve coverage.
- `--device auto` uses CUDA when available, else CPU.
- Training saves `your_checkpoint.pt` as the training checkpoint plus `your_checkpoint.infer.pt` as the inference model whenever a new best model is found. Checkpoints allow training to be resumed from the last save. Inference models remove the checkpoint overhead to be much smaller, intended for use when training is finished.

## Smoke tests for train

```powershell
[.venv\Scripts\Activate.ps1]
# Quick smoke test
python train.py --train-file smoke_passwords.txt --format list --training-checkpoint smoke.pt --epochs 1 --batch-size 8 --learning-rate 1e-3 --embedding-dim 32 --hidden-dim 64 --num-layers 1 --min-len 1 --max-len 30 --val-split 0.2

# Fuller smoke test
python train.py --train-file smoke_passwords.txt --format list --training-checkpoint smoke.pt --epochs 100 --batch-size 8 --learning-rate 1e-3 --embedding-dim 64 --hidden-dim 128 --num-layers 1 --min-len 1 --max-len 30 --val-split 0
```

## Smoke tests for generate

```powershell
[.venv\Scripts\Activate.ps1]
python generate.py --model smoke.infer.pt --output smoke_guesses.tsv --top 5 --min-len 1 --max-len 16 --top-next 12 --min-next-prob 1e-6 --max-expanded-nodes 10000 --progress-every 0

python generate.py --model smoke.infer.pt --output smoke_guesses.tsv --top 20 --min-len 6 --max-len 16 --top-next 8 --min-next-prob 1e-5 --min-prob 1e-12 --max-expanded-nodes 50000 --progress-every 1000
```

## Smoke tests for score

```powershell
[.venv\Scripts\Activate.ps1]
# Should succeed: present in the tiny training set and in generated guesses
python score.py --model smoke.infer.pt --password password --min-len 1 --max-len 16 --top-next 12 --min-next-prob 1e-6

# Should fail: contains an out-of-vocabulary character and should report membership=False
python score.py --model smoke.infer.pt --password nope~
```

* Tiny training input:
  * smoke_passwords.txt
* Output:
  * Training checkpoint: smoke.pt
  * Inference model: smoke.infer.pt
  * Generated guesses: smoke_guesses.tsv
