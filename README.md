# What Am I Holding? — Pictures and Words in the Same Language 🤲

ENGR-126 · Vibe Coding with AI · VCU College of Engineering · Project 12

Hold an object up to your webcam, press **Name It**, and the app answers with a full sentence like *"A person drinking from a green water bottle."* It uses **CLIP**, a pretrained AI model that turns both pictures and sentences into lists of numbers in the same "space", so the sentence whose numbers point in the most similar direction as the picture wins.

CLIP was **not trained on your objects**. It does zero-shot matching between a picture and your word lists. Everything runs locally on your laptop, and the internet is only used for the first model download.

The app also measures how your laptop performs (model loading, sentence preparation, naming speed, RAM and GPU memory) and has a built-in benchmark that compares both models and all three word levels.

## How it works

1. OpenCV reads the webcam on a background thread, so the video never freezes.
2. Three text files (`objects.txt`, `colors.txt`, `actions.txt`) are combined into every possible sentence.
3. CLIP's **text encoder** turns every sentence into an embedding (512 numbers for Small CLIP, 768 for Large CLIP). This is done once per model and word level, then cached.
4. When you press **Name It**, CLIP's **image encoder** turns the webcam frame into a vector in the same space. Cosine similarity picks the sentence that matches best.
5. If the best match is weak, or the top two are too close, the app says it's not sure instead of guessing.

## Requirements

- Python 3.11 recommended (the requirements were tested on Windows with Python 3.11)
- A webcam
- An NVIDIA GPU is optional. It works much faster on one, but CPU works too.
- Packages (see `requirements.txt`): `torch`, `transformers` (4.45 or newer, below 5), `opencv-python`, `Pillow`, `psutil`
- `tkinter` comes with Python.
- Disk space and internet for the first model download:

| Model | Parameters | Download | RAM needed (approx.) |
|-------|-----------|----------|----------------------|
| Small CLIP (ViT-B/32) | ≈151 M | ≈600 MB | ≈800 MB |
| Large CLIP (ViT-L/14) | ≈428 M | ≈1.7 GB | ≈2.5 GB |

## Setup

The order matters, because the normal PyPI `torch` on Windows is CPU-only.

**Step 1 — install PyTorch first**

With an NVIDIA GPU:

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

CPU-only laptop:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Step 2 — install everything else**

```
pip install -r requirements.txt
```

**Step 3 — run it**

```
python main.py
```

Or use the green Run button in PyCharm. The terminal prints the Python and PyTorch versions and whether CUDA is available. If it says `CUDA available: False` but you have an NVIDIA GPU, you probably installed the CPU build of PyTorch. Reinstall it with the `cu128` command above.

On the first run, the app creates the three word files with starter words if they don't exist, and downloads the selected CLIP model.

## Using the app

The control panel has six sections: model, word level, controls, answer, top five guesses, and laptop performance.

| Key | Action |
|-----|--------|
| `N` | **Name It**: identify what's in the camera view |
| `A` | **Auto** on/off: keep identifying continuously |
| `R` | **Reload Words**: re-read the three word files |
| `1` / `2` / `3` | Choose the word level |
| `M` | Switch between Small and Large CLIP |

(Keyboard shortcuts are ignored while you're typing in a text box or dropdown.)

### Model and device

Pick **Small CLIP** or **Large CLIP**, and **GPU (CUDA)** or **CPU** from the Device dropdown. The "Loaded:" line shows which model is currently in memory.

### Word levels

| Level | Sentences built | With the starter words |
|-------|-----------------|------------------------|
| 1. Objects only | "A person holding a pen." | 50 |
| 2. Objects + Colors | "A person holding a red pen." | 550 |
| 3. Objects + Colors + Actions | "A person drinking from a green water bottle." | 4,400 |

More sentences means more choices, so naming gets harder and preparation takes longer. Click **Prepare / Rebuild sentences** after changing the level or model. The app caches the encoded sentences, so switching back is fast.

### Reading the answer

- The big text is the best guess, with a smaller line of detail under it.
- **Top Five Guesses** shows the five best sentences, each with a CLIP score and a bar.
- **CLIP score** = 100 × cosine similarity between the image and the sentence. Good webcam matches usually land around 24–32, and unrelated text around 15–20.
- The bars show a *relative match* (softmax over the current candidate list). It shows how strongly CLIP prefers one sentence over the others. It is **not** the probability that the guess is correct, and the bars shrink when there are many candidates.

### The "I'm not sure" rule

Two sliders decide when the app refuses to guess:

- **Weak score** (default 21): if the best CLIP score is below this, it says *"I'm not sure what you're holding."*
- **Margin** (default 0.4): if #1 and #2 are closer than this, it says *"I'm not sure… maybe A or B."*

### Customizing the word lists

Edit these files in the same folder as the script, one entry per line. Lines starting with `#` are ignored. Save the file, then press `R` in the app (or click **Reload Words**). **Open word files folder** opens the folder for you.

| File | Contents | Example |
|------|----------|---------|
| `objects.txt` | Things to recognize | `water bottle` |
| `colors.txt` | Colors | `light blue` |
| `actions.txt` | Verbs that fit "A person ___ a red pen." | `drinking from` |

Lines longer than 50 characters are skipped, since CLIP reads at most 77 tokens. Because CLIP only knows how to match words you list, an object that isn't in `objects.txt` will be matched to the closest thing that is.

### Performance tools

- **Save Measurement** appends the current model, device, timings, and memory numbers to `performance_log.csv`.
- **Run Benchmark** tests both models at all three word levels, using the same captured webcam frame for every test. For each configuration it times model loading and sentence preparation, runs one cold naming and three more, and reports the median. It records memory use, and the results go to `benchmark_results.csv`. Click **Cancel Benchmark** to stop it. If system RAM gets too low (under 500 MB free) or a configuration runs out of memory, it stops safely and marks the remaining rows as `NOT RUN`. When it finishes, your original model and word level are restored.
- The **Laptop Performance** panel shows model, device, loading time, candidate count, sentence preparation time, naming time, RAM (RSS now and peak), GPU memory, and Auto rate.

## Files

```
main.py                     the app
requirements.txt            Python packages
objects.txt                 editable object list (created on first run)
colors.txt                  editable color list
actions.txt                 editable action list
benchmark_results.csv       written by Run Benchmark
benchmark_test_image.jpg    the frame every benchmark test used
performance_log.csv         written by Save Measurement
```

## Settings you can tweak

At the top of the script under "Settings you may want to change":

| Setting | What it does |
|---------|--------------|
| `CAMERA_INDEX` | 0 = built-in webcam, 1 = a USB webcam |
| `CAMERA_WIDTH`, `CAMERA_HEIGHT` | Requested camera size (default 1280x720) |
| `DEFAULT_WEAK_SCORE`, `DEFAULT_MARGIN` | Starting values for the "I'm not sure" sliders |
| `PROMPT_PREFIX` | Text added in front of every sentence when CLIP encodes it (default `"a photo of "`) |
| `TEXT_BATCH_SIZE` | Sentences encoded per batch |
| `BENCH_NAME_RUNS` | Timed naming runs per benchmark configuration |
| `LOW_MEMORY_LIMIT_MB` | Stop work if free RAM drops below this |
| `AUTO_MIN_INTERVAL_S` | Extra pause between Auto identifications |
| `DEFAULT_LEVEL` | Word level the app starts on |

## Troubleshooting

- **"Missing package" pop-up**: follow the install steps above and run `pip install -r requirements.txt` again.
- **Torch is CPU-only or CUDA isn't detected**: install PyTorch with the `cu128` index URL *before* the other packages.
- **Webcam doesn't open**: close Zoom, Teams, and the Camera app. On Windows, check *Settings → Privacy & security → Camera*. You can also try `CAMERA_INDEX = 1`.
- **Out-of-memory errors with Large CLIP**: switch to Small CLIP, use CPU if the GPU is full, or use a smaller word level.
- **Wrong or "not sure" answers**: add the object to `objects.txt`, improve the lighting, hold the object close and centered, or adjust the sliders. Level 3 has the most choices, so it's the hardest.
- **Slow first run**: the model is downloading, and the first load is always the slowest.
