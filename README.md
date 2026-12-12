# Unified Speech-to-Text + Emotion

One model that listens to a clip of speech and gives both the words and the speaker's emotion, so that TV closed captions can show how a line was said, for example `[SURPRISE] oh my god`.

**Team:** Donghao Li, Adhitya Srinivasan, Duncan McBrien

## What the project does

Closed captions show what was said but not how it was said. We train one model for both jobs:

- **Speech to text:** audio to letters (a-z, apostrophe, space).
- **Emotion:** one of neutral, joy, anger or surprise.

**Data:** [LibriSpeech](https://www.openslr.org/12) (read audiobooks, transcripts only) and [MELD](https://affective-meld.github.io/) (clips from *Friends*, transcripts and emotions), with their standard splits.

| Split | LibriSpeech | MELD |
|---|---|---|
| Train | train-clean-100 | train |
| Validation | dev-clean | dev |
| Test | test-clean | test |

**Model:**

1. WavLM-Large turns the audio into frames. It is pretrained, and we keep training it.
2. A 12-layer transformer reads the frames. Its layers alternate between looking at the past and at the future.
3. Every layer has 2 expert MLPs, and a router sends each frame to one of them (a mixture of experts).
4. A learned "mode" vector in front tells the transformer which job to do: one pass for text, one for emotion.
5. A CTC head outputs the letters, and an emotion head outputs the emotion.

**Training has two stages.** Stage 1 trains on LibriSpeech only, for speech to text. The final model starts from stage 1 and trains for 1 epoch on LibriSpeech and MELD together.

## Results (test set)

| | Stage 1 | Final model |
|---|---|---|
| LibriSpeech word error rate | 15.56% | **12.28%** |
| LibriSpeech character error rate | 7.08% | **6.33%** |
| MELD word error rate | 56.71% | **54.55%** |
| MELD emotion accuracy | not trained | **54.91%** |
| MELD emotion balanced accuracy | not trained | **50.29%** |

Lower is better for error rates; guessing would give 25% balanced accuracy. The full scores, confusion matrices and sample captions are in `results/`.

![Training loss of the final model](results/final_model_training_loss.png)

## Files

```
code/
  MELD_csv_filter.ipynb            1. keeps the MELD rows with our 4 emotions
  meld_video_to_audio.ipynb        2. converts the MELD videos to 16 kHz mono audio
  MELD_visuals.ipynb               3. makes the MELD plots
  build_dataset.ipynb              4. combines MELD + LibriSpeech into labels.csv + audio.tar per split
  training_validation_eval.ipynb   5. trains, validates and tests the model
results/
  final_model_eval_results.txt     all scores of the final model
  stage1_eval_results.txt          all scores of stage 1
  final_model_training_loss.png    training loss graph
requirements.txt                   Python packages
```

The data and the trained weights are too big for GitHub. They are in our [Google Drive folder](https://drive.google.com/drive/folders/1FftE_Izmd6ELPFDt-JrX57kJLWt6kdPX):

```
Unified_STT_Emotion/
  Data/Training data/   labels.csv, audio.tar
  Data/validation/      labels.csv, audio.tar
  Data/Eval/            labels.csv, audio.tar
  Model/encoder_alternating_moe2_task_L12_wl1_do0.1/   final model weights
  Model/encoder_libri_alternating_L12_wl1_do0.1/       stage-1 weights
```

Each `labels.csv` has the columns `filename`, `transcript`, `emotion`, `emotion_id` (0 to 3, or -100 for LibriSpeech) and `source`.

## How to run

You only need `code/training_validation_eval.ipynb` and the Drive folder. The data there is already prepared.

**Hardware:** an NVIDIA GPU with at least 12 GB of memory and bf16 support (on Colab, an L4 or A100; not a T4), and about 30 GB of free disk space.

### Option A: Google Colab

1. Open the Drive folder above, then choose **Organize > Add shortcut** and put it in **My Drive**. Keep the name `Unified_STT_Emotion`.
2. Open `code/training_validation_eval.ipynb` in Colab and pick a GPU runtime (L4 or A100). Run `!pip install transformers==5.25.1` in a new cell first.
3. Follow "Test the trained model" or "Train the model" below. Cell 1 asks for access to your Drive.

### Option B: your own computer

1. Download the Drive folder. Unzip it if needed and keep the folder layout above.
2. Install the packages (Python 3.13):
   ```
   pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```
3. In cell 1 of the notebook, change the two paths in the line that starts with `ROOT, DRIVE = r"C:\...`. `DRIVE` is the folder you downloaded. `ROOT` is an empty folder for the unpacked audio and new results.

### Test the trained model (no training)

1. In cell 1, change the `INIT_RUN` line to:
   ```python
   INIT_RUN = "encoder_alternating_moe2_task_L12_wl1_do0.1"
   ```
2. Run cell 1. It loads the trained model and prints its validation scores: LibriSpeech WER 0.1149, MELD WER 0.5470, emotion accuracy 0.5481, balanced accuracy 0.5132.
3. For the test scores, run this in a new cell:
   ```python
   print("\n".join(summary("Test", evaluate(loader(eval_ds, shuffle=False)))))
   ```

### Train the model

Run all cells. This trains the final model from the stage-1 weights, then validates and tests it. It took 77 minutes on an RTX 5070 Ti. Weights and `eval_results.txt` are saved in a `Model_...` folder inside `ROOT`.

Optional settings go in a new cell above cell 1:

```python
import os
os.environ["STT_SMOKE"] = "1"        # quick 15-batch test of the whole notebook
os.environ["STT_STAGE"] = "stage1"   # train stage 1 from scratch instead of the final model
```

The random seed is fixed at 42. A new training run should land close to our scores, but not match them exactly.

### Rebuild the data from scratch (optional)

1. Download MELD from its website and unpack its train, dev and test archives.
2. Run `MELD_csv_filter.ipynb`, then `meld_video_to_audio.ipynb`, in the folder with the MELD files.
3. Put the audio on Google Drive as `MELD_data/train`, `MELD_data/dev` and `MELD_data/test`. Each folder needs its `.wav` files and a `labels.csv` with at least the columns `filename` (the `.wav` name), `Emotion` and `Utterance`.
4. Run `build_dataset.ipynb` on Colab. It downloads LibriSpeech and writes `labels.csv` and `audio.tar` for each split.

`MELD_visuals.ipynb` reads the table made by `meld_video_to_audio.ipynb`; set the path in its second cell to your copy.
