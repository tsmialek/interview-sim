# Vocare Interview Simulator

Speech analysis and candidate evaluation module for a job interview simulator: recording, transcription and assessment of the candidate's answers (speech fluency, professionalism, style and semantics).

**Authors: Tomasz Śmiałek, Bartłomiej Kłuś, Kacper Jóźwik**

_Project description: [docs/NLP - Opis projektu.pdf](docs/NLP%20-%20Opis%20projektu.pdf)_

## Setup

To start working with the project you need conda installed. Create the environment and register the Jupyter kernel:

```bash
# create the environment
conda env create -f environment.yml

# activate it
conda activate interview-sim

# register the kernel (for Jupyter Notebook)
python -m ipykernel install --user --name interview-sim

# enable the project git hooks (data validation before commit)
git config core.hooksPath .githooks
```

The Polish `spaCy` model (`pl_core_news_md`) is installed together with the environment.

After `environment.yml` changes, update an existing environment with:

```bash
conda env update -f environment.yml --prune
```

## OpenAI API

Question generation and answer feedback (`src/question.py`, `src/feedback.py`) call the OpenAI API through `OpenAiClient` (`src/openai_client.py`). The `openai` package comes with the environment.

You need your own API key from [platform.openai.com/api-keys](https://platform.openai.com/api-keys). The account needs API credits, which are billed separately from a ChatGPT subscription.

The client reads the key from the `OPENAI_API_KEY` environment variable. Store it in the conda environment, so it is set on every `conda activate` and never ends up in the repository:

```bash
conda env config vars set OPENAI_API_KEY=<YOUR_KEY> -n interview-sim
conda deactivate && conda activate interview-sim
```

Check that Python sees it (restart the Jupyter kernel first):

```python
import os
print("OPENAI_API_KEY" in os.environ)  # True
```

Usage:

```python
from openai_client import OpenAiClient
from question import generate_question

client = OpenAiClient(model="<MODEL_NAME>")
question = generate_question("Backend developer, .NET", client)
```

Never put the key in code, notebooks or committed files. Calls send the answer transcript to OpenAI.

#### Default model used in project is `gpt-6-luna`

## Application

The Gradio app covers the whole path: job description, question, recorded answer, assessment.

1. Create or update the conda environment (see [Setup](#setup)).
2. Set the OpenAI key (see [OpenAI API](#openai-api)). The app also reads `OPENAI_API_KEY` from a `.env` file in the project root, which Git ignores. Without a key you still get the transcript and fluency, but no generated question and no scores.
3. Download the HerBERT model (see [DVC setup](#dvc-setup)). `dvc pull` without arguments also downloads the sample recordings:

   ```bash
   dvc pull models/herbert-terms.dvc
   ```

4. Start the app from the project root:

   ```bash
   python src/app.py
   ```

The browser opens at <http://127.0.0.1:7860>. The first start also downloads the Whisper model (about 1.6 GB).

Record an answer with the microphone or upload a file, e.g. `data/audio/rec_005.wav`. Processing runs on the CPU and takes about 35-40 s for a 70 s answer. The recording stays on your computer; the transcript is sent to OpenAI for the assessment.

Until `src/pipeline.py` is merged, the app uses `src/interim_pipeline.py`, which has the same interface.

## Data

Recordings and annotations are versioned with [DVC](https://dvc.org/) and stored in a private Google Drive folder. Git keeps only the small `.dvc` pointer files. Recordings are personal data, so never commit them to Git.

### DVC setup

The remote is already defined in `.dvc/config`. You only need access to the Drive folder and the OAuth client secret, which you get from a project member outside the repository. Your Google account must also be added as a test user of the OAuth app.

Save the secret in `.dvc/config.local`, which is ignored by Git:

```bash
dvc remote modify --local gdrive gdrive_client_secret <CLIENT_SECRET>
```

Never put the secret in `.dvc/config`.

Download the data (on first use a browser window opens for Google sign-in):

```bash
dvc pull
```

### Adding or changing data

```bash
# start tracking a folder, or record changes in it
dvc add data/audio

# commit the pointer file
git add data/audio.dvc data/.gitignore
git commit -m "Update audio data"

# upload the data and then share the pointer
dvc push
git push
```

After someone else changes the data, run `git pull` and then `dvc pull`.

### Validating data

Run the validator after adding or editing recordings, transcripts, `recordings.csv` or `terms_it.csv`:

```bash
python src/validate_data.py               # full check
python src/validate_data.py --skip-audio  # without data/audio, e.g. before dvc pull
```

It checks that every recording has a transcript and a manifest row, that terms in `{form|term}` exist in the dictionary, that fillers are only `yyy` / `eee` / `mmm`, and that audio is 16 kHz mono 16-bit WAV. Errors make it exit with code 1, warnings (duration outside 45–90 s, digits, a dictionary term without braces) are for review.

With the hooks enabled (see [Setup](#setup)), it also runs automatically before every commit that touches `data/`. The hook blocks the commit when there are errors and prints the report (in VS Code: the error dialog, or Output → Git). Audio is checked only when `data/audio.dvc` is staged. To commit anyway, use `git commit --no-verify`.

### Handling DVC conflicts

```bash
git config merge.dvc.name 'DVC merge driver'
git config merge.dvc.driver 'dvc git-hook merge-driver --ancestor %O --our %A --their %B'
```

This handles adding new files to the same folder on different branches. It does not resolve simultaneous changes to the same file.
