"""
==============================================================================
 What Am I Holding?  —  Pictures and Words in the Same Language
 ENGR-126 Vibe Coding with AI · VCU College of Engineering · Project 12
==============================================================================

HOW IT WORKS (the short version)
  1. OpenCV reads the webcam on a background thread, so the video never freezes.
  2. Three text files (objects.txt, colors.txt, actions.txt) are combined into
     every possible sentence, e.g. "A person drinking from a green water bottle."
  3. CLIP's TEXT encoder turns every sentence into a vector of numbers
     (an "embedding": 512 numbers for Small CLIP, 768 for Large CLIP).
     This is done ONCE per model + word level and then cached.
  4. When you press Name It, CLIP's IMAGE encoder turns the webcam frame into a
     vector in the SAME space. Cosine similarity measures which sentence vector
     points in the most similar direction -> that sentence is the answer.
  5. CLIP was NOT trained on your objects. It is a pretrained model doing
     "zero-shot" matching between pictures and sentences. All inference runs
     locally on your laptop; only the first model download uses the internet.

RUN:   python what_am_i_holding.py      (or the green Run button in PyCharm)
KEYS:  N = Name It    A = Auto on/off    R = Reload word files
       1 / 2 / 3 = word level            M = switch Small / Large model

FILES THE PROGRAM CREATES (all in the same folder as this .py file)
  objects.txt, colors.txt, actions.txt   editable word lists
  benchmark_results.csv                  rows written by "Run Benchmark"
  benchmark_test_image.jpg               the frame every benchmark test used
  performance_log.csv                    rows written by "Save Measurement"
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import csv
import gc
import os
import platform
import queue
import statistics
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import ttk, messagebox

# Quiet two harmless warnings that Hugging Face prints on Windows.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    import cv2
    import psutil
    from PIL import Image, ImageTk
    import torch
    from transformers import CLIPModel, CLIPProcessor
except ImportError as missing_package:
    # Show a friendly pop-up instead of a long traceback.
    _root = tk.Tk()
    _root.withdraw()
    messagebox.showerror(
        "Missing package",
        f"A required package is not installed:\n\n{missing_package}\n\n"
        "Open the PyCharm terminal and follow the install steps in README.md.",
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Settings you may want to change
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0              # 0 = built-in webcam. Try 1 for a USB webcam.
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720   # requested size; the camera may pick another

# "I'm not sure" rule (both are adjustable with sliders in the app).
#   CLIP score = 100 x cosine similarity (the same scale CLIP itself uses).
#   Typical good matches from a webcam land around 24-32; unrelated text ~15-20.
DEFAULT_WEAK_SCORE = 21.0     # best CLIP score below this -> "I'm not sure what you're holding."
DEFAULT_MARGIN = 0.4          # #1 minus #2 below this -> "I'm not sure... maybe A or B."

PROMPT_PREFIX = "a photo of "  # added in front of every sentence ONLY when CLIP encodes it
TEXT_BATCH_SIZE = 256          # sentences encoded per batch (progress updates each batch)
BENCH_NAME_RUNS = 3            # timed naming runs per benchmark configuration (after 1 cold run)
LOW_MEMORY_LIMIT_MB = 500      # stop work safely if free system RAM drops below this
AUTO_MIN_INTERVAL_S = 0.0      # extra pause between Auto identifications (0 = as fast as possible)

APP_DIR = Path(__file__).resolve().parent
OBJECTS_FILE = APP_DIR / "objects.txt"
COLORS_FILE = APP_DIR / "colors.txt"
ACTIONS_FILE = APP_DIR / "actions.txt"
BENCHMARK_CSV = APP_DIR / "benchmark_results.csv"
MEASUREMENT_CSV = APP_DIR / "performance_log.csv"
BENCHMARK_IMAGE = APP_DIR / "benchmark_test_image.jpg"

MODELS = {
    "Small CLIP (ViT-B/32)": {
        "repo": "openai/clip-vit-base-patch32", "params": "≈151 M parameters",
        "download": "≈600 MB", "ram_mb": 800,
    },
    "Large CLIP (ViT-L/14)": {
        "repo": "openai/clip-vit-large-patch14", "params": "≈428 M parameters",
        "download": "≈1.7 GB", "ram_mb": 2500,
    },
}
MODEL_NAMES = list(MODELS)
SMALL_MODEL, LARGE_MODEL = MODEL_NAMES

LEVELS = ["Objects only", "Objects + Colors", "Objects + Colors + Actions"]
DEFAULT_LEVEL = 1             # start with Objects + Colors
DEFAULT_ACTION = "holding"    # used when actions are not part of the level

GPU_LABEL, CPU_LABEL = "GPU (CUDA)", "CPU"
MB = 1024 * 1024

# Starter words: 50 objects x 11 colors x 8 actions = 50 / 550 / 4,400 sentences,
# which matches the ~50 / ~500 / ~4,000 sizes the performance tests ask for.
STARTER_OBJECTS = [
    "pen", "pencil", "marker", "phone", "banana", "apple", "book", "calculator",
    "water bottle", "headphones", "keys", "mug", "notebook", "laptop",
    "computer mouse", "remote control", "wallet", "sunglasses", "eyeglasses",
    "scissors", "stapler", "ruler", "eraser", "highlighter", "roll of tape",
    "charging cable", "earbuds case", "coffee cup", "soda can", "spoon", "fork",
    "toothbrush", "comb", "hairbrush", "tennis ball", "orange", "sandwich",
    "granola bar", "bag of chips", "plate", "bowl", "baseball cap", "glove",
    "sock", "teddy bear", "umbrella", "flashlight", "candle", "potted plant",
    "tissue box",
]
STARTER_COLORS = ["red", "blue", "green", "yellow", "black", "white", "orange",
                  "purple", "pink", "brown", "gray"]
STARTER_ACTIONS = ["holding", "writing with", "pointing with", "eating",
                   "drinking from", "using", "showing", "looking at"]

WORD_FILES = {
    "objects": (OBJECTS_FILE, STARTER_OBJECTS),
    "colors": (COLORS_FILE, STARTER_COLORS),
    "actions": (ACTIONS_FILE, STARTER_ACTIONS),
}
FILE_HEADERS = {
    "objects": "# objects.txt - one object per line (for example: water bottle)\n",
    "colors": "# colors.txt - one color per line (for example: light blue)\n",
    "actions": "# actions.txt - one action per line, written so it fits\n"
               "# 'A person ___ a red pen.'  (for example: drinking from)\n",
}
FILE_FOOTER_NOTE = "# Lines starting with # are ignored. Save this file, then press R in the app.\n"
MAX_WORD_LENGTH = 50          # longer lines are skipped (CLIP reads at most 77 tokens)


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------
CUDA_OOM_ERROR = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)


class Cancelled(Exception):
    """Raised when the user cancels the benchmark."""


def ram_available_mb():
    """Free system RAM (all programs), used only for the low-memory safety checks."""
    return psutil.virtual_memory().available / MB


def process_memory_mb(proc):
    """
    Memory used by THIS program (not the whole system):
      rss  = Resident Set Size: RAM this process is using right now.
      peak = Windows 'peak working set': the highest RSS since the program started.
             (Only Windows reports it; returns None elsewhere.)
    """
    info = proc.memory_info()
    peak = getattr(info, "peak_wset", None)
    return info.rss / MB, (peak / MB if peak else None)


def gpu_memory_mb():
    """(allocated now, peak since last reset) by PyTorch on the GPU, in MB."""
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None, None
    return torch.cuda.memory_allocated() / MB, torch.cuda.max_memory_allocated() / MB


def device_description(device):
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    return platform.processor() or "CPU"


def is_memory_error(error):
    text = str(error).lower()
    return (isinstance(error, (MemoryError, CUDA_OOM_ERROR))
            or "out of memory" in text or "not enough memory" in text
            or "defaultcpuallocator" in text or "paging file" in text)


def friendly_error(error):
    """Turn an exception into one readable line for the status bar / CSV."""
    message = str(error).strip().replace("\n", " ")
    if len(message) > 300:
        message = message[:300] + "…"
    if is_memory_error(error):
        return f"Out of memory: {message}"
    if isinstance(error, OSError):
        return ("Could not load the model files (the first download needs internet): "
                f"{message}")
    return f"{type(error).__name__}: {message}"


def round4(value):
    return None if value is None else round(value, 4)


def append_csv(path, fieldnames, rows):
    """
    Append rows to a CSV file that opens cleanly in Excel.
    If the file is locked (usually because it is open in Excel), write to a new
    time-stamped file instead and return that path.
    """
    def _write(target):
        is_new = not target.exists()
        with open(target, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if is_new:
                writer.writeheader()
            writer.writerows(rows)
    try:
        _write(path)
        return path
    except PermissionError:
        alternative = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}.csv")
        _write(alternative)
        return alternative


# ---------------------------------------------------------------------------
# Word files
# ---------------------------------------------------------------------------
def create_word_files_if_missing():
    """Create objects.txt / colors.txt / actions.txt with starter words on the first run."""
    created = []
    for key, (path, starters) in WORD_FILES.items():
        if not path.exists():
            path.write_text(FILE_HEADERS[key] + FILE_FOOTER_NOTE + "\n".join(starters) + "\n",
                            encoding="utf-8")
            created.append(path.name)
    return created


def read_word_file(path):
    """
    Read one word file safely. Returns (words, warnings).
      - empty lines and '#' comment lines are ignored
      - "pen, pencil" on one line is split into two words
      - extra spaces are removed, duplicates (ignoring capitals) are dropped
    """
    warnings = []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="cp1252", errors="replace")
        warnings.append(f"{path.name}: not saved as UTF-8, read it anyway")

    words, seen, duplicates = [], set(), 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for part in line.replace(";", ",").split(","):
            word = " ".join(part.split()).strip(" .\"'")
            if not word:
                continue
            if len(word) > MAX_WORD_LENGTH:
                warnings.append(f"{path.name} line {line_number}: skipped (longer than "
                                f"{MAX_WORD_LENGTH} characters)")
                continue
            if word.lower() in seen:
                duplicates += 1
                continue
            seen.add(word.lower())
            words.append(word)
    if duplicates:
        warnings.append(f"{path.name}: ignored {duplicates} duplicate line(s)")
    if not words:
        warnings.append(f"{path.name} has no words")
    return words, warnings


def load_all_words():
    """Read all three word files (creating any that are missing). Returns (words, messages)."""
    messages = []
    created = create_word_files_if_missing()
    if created:
        messages.append("Created " + ", ".join(created))
    words = {}
    for key, (path, _) in WORD_FILES.items():
        try:
            words[key], warnings = read_word_file(path)
        except OSError as error:
            words[key], warnings = [], [f"Could not read {path.name}: {error}"]
        messages.extend(warnings)
    return words, messages


# ---------------------------------------------------------------------------
# Sentence generation
# ---------------------------------------------------------------------------
def is_plural(object_phrase):
    """
    Rough English rule so we write "holding keys" instead of "holding a keys".
    The 'head' noun is the word before 'of' ("bag of chips" -> bag) or the last word.
    """
    lower = object_phrase.lower()
    head = lower.split(" of ")[0].split()[-1] if " of " in lower else lower.split()[-1]
    return head.endswith("s") and not head.endswith(("ss", "us", "is"))


def noun_phrase(object_word, color=None):
    """'pen' + 'blue' -> 'a blue pen';  'apple' -> 'an apple';  'keys' + 'black' -> 'black keys'."""
    core = f"{color} {object_word}" if color else object_word
    if is_plural(object_word):
        return core
    article = "an" if core[0].lower() in "aeiou" else "a"
    return f"{article} {core}"


def generate_candidates(words, level):
    """
    Build every candidate sentence for a word level.
    Returns a list of (sentence, noun_phrase) pairs.
      level 0  Objects only               -> "A person holding a pen."
      level 1  Objects + Colors           -> "A person holding a blue pen."
      level 2  Objects + Colors + Actions -> "A person writing with a blue pen."
    """
    objects = words.get("objects", [])
    colors = words.get("colors", [])
    actions = words.get("actions", [])
    if not objects:
        raise ValueError("objects.txt has no objects - add some and press R.")
    if level >= 1 and not colors:
        raise ValueError("colors.txt is empty - add colors or choose 'Objects only'.")
    if level >= 2 and not actions:
        raise ValueError("actions.txt is empty - add actions or choose a lower level.")

    action_list = actions if level == 2 else [DEFAULT_ACTION]
    color_list = colors if level >= 1 else [None]
    candidates, seen = [], set()
    for action in action_list:
        for obj in objects:
            for color in color_list:
                phrase = noun_phrase(obj, color)
                sentence = f"A person {action} {phrase}."
                if sentence.lower() not in seen:
                    seen.add(sentence.lower())
                    candidates.append((sentence, phrase))
    return candidates


def describe_count(words, level):
    """Text like '550 sentences = 50 objects × 11 colors' computed from the real lists."""
    try:
        count = len(generate_candidates(words, level))
    except ValueError as error:
        return 0, str(error)
    parts = [f"{len(words['objects'])} objects"]
    if level >= 1:
        parts.append(f"{len(words['colors'])} colors")
    if level >= 2:
        parts.append(f"{len(words['actions'])} actions")
    return count, f"{count:,} sentences = " + " × ".join(parts)


def decide_answer(top, weak_score, margin):
    """
    The "I'm not sure" rule. Uses the real ranked results:
      1. If the best CLIP score is below weak_score  -> evidence is weak.
      2. If #1 beats #2 by less than margin          -> it's a close call.
      3. Otherwise                                   -> announce the #1 sentence.
    Returns (text to show, kind) where kind is 'confident', 'weak' or 'close'.
    """
    best = top[0]
    if best["score"] < weak_score:
        return "I'm not sure what you're holding.", "weak"
    if len(top) > 1 and best["score"] - top[1]["score"] < margin:
        second = top[1]
        if best["np"].lower() != second["np"].lower():
            return f"I'm not sure… maybe {best['np']} or {second['np']}.", "close"
        first_text = best["sentence"].rstrip(".")
        first_text = first_text[0].lower() + first_text[1:]
        second_text = second["sentence"].rstrip(".")
        second_text = second_text[0].lower() + second_text[1:]
        return f"I'm not sure… maybe {first_text} or {second_text}.", "close"
    return best["sentence"], "confident"


# ---------------------------------------------------------------------------
# CLIP engine: loading, text encoding, image naming
# ---------------------------------------------------------------------------
def _embedding_tensor(output, kind):
    """
    get_text_features / get_image_features return a plain tensor in most
    Transformers versions; some newer versions return an output object instead.
    This accepts either so the program works across versions.
    """
    if isinstance(output, torch.Tensor):
        return output
    for name in (f"{kind}_embeds", "pooler_output"):
        value = getattr(output, name, None)
        if isinstance(value, torch.Tensor):
            return value
    raise TypeError(f"Unexpected CLIP output type: {type(output).__name__}")


class ClipEngine:
    """Wraps one loaded CLIP model. Only the background worker thread calls these methods."""

    def __init__(self):
        self.model = None
        self.processor = None
        self.model_name = None
        self.device = "cpu"
        self.dtype = torch.float32

    def sync(self):
        """GPU work runs asynchronously; wait for it so timings are real."""
        if self.device == "cuda":
            torch.cuda.synchronize()

    def unload(self):
        self.model = None
        self.processor = None
        self.model_name = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, model_name, device, status_callback):
        """
        Load a pretrained CLIP model. Returns a dict with load time and notes.
        Tries the local cache first, so we can honestly say whether the load
        time includes a download.
        """
        spec = MODELS[model_name]
        free_mb = ram_available_mb()
        if free_mb < spec["ram_mb"]:
            raise MemoryError(f"only {free_mb:,.0f} MB of RAM free; {model_name} needs about "
                              f"{spec['ram_mb']:,} MB. Close other programs and try again.")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but PyTorch cannot see a GPU.")

        self.unload()   # free the old model first so two never sit in memory together
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        try:
            processor = CLIPProcessor.from_pretrained(spec["repo"], local_files_only=True)
            model = CLIPModel.from_pretrained(spec["repo"], local_files_only=True)
            note = "loaded from local cache"
        except Exception:
            status_callback(f"Downloading {model_name} ({spec['download']}, first time only)")
            processor = CLIPProcessor.from_pretrained(spec["repo"])
            model = CLIPModel.from_pretrained(spec["repo"])
            note = "first load - includes download time"

        model.eval()
        if device == "cuda":
            model = model.to("cuda").half()     # half precision: faster, half the GPU memory
            dtype = torch.float16
        else:
            dtype = torch.float32
        self.model, self.processor = model, processor
        self.model_name, self.device, self.dtype = model_name, device, dtype
        self.sync()
        load_seconds = time.perf_counter() - start
        return {"model": model_name, "device": device, "load_s": load_seconds, "note": note,
                "device_name": device_description(device)}

    @torch.inference_mode()
    def encode_texts(self, sentences, progress_callback=None, cancel_event=None):
        """
        Encode sentences into normalized CLIP text embeddings, in batches.
        Includes tokenizing + the text encoder. Returns a tensor [N, D] on the model's device.
        """
        if self.model is None:
            raise RuntimeError("No model is loaded.")
        texts = [PROMPT_PREFIX + s[0].lower() + s[1:].rstrip(".") for s in sentences]
        chunks = []
        for start in range(0, len(texts), TEXT_BATCH_SIZE):
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled()
            if ram_available_mb() < LOW_MEMORY_LIMIT_MB:
                raise MemoryError("system RAM is almost full - stopped encoding safely")
            batch = texts[start:start + TEXT_BATCH_SIZE]
            inputs = self.processor(text=batch, return_tensors="pt",
                                    padding=True, truncation=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()
                      if k in ("input_ids", "attention_mask")}
            features = _embedding_tensor(self.model.get_text_features(**inputs), "text")
            chunks.append(features / features.norm(dim=-1, keepdim=True))
            if progress_callback:
                progress_callback(min(start + TEXT_BATCH_SIZE, len(texts)), len(texts))
        embeddings = torch.cat(chunks)
        self.sync()
        return embeddings

    @torch.inference_mode()
    def name_image(self, pil_image, text_embeddings, k=5):
        """
        Encode one image and rank all cached sentences.
        Timing covers: image preprocessing + image encoder (encode_s) and
        similarity + softmax + top-k (rank_s). Text encoding is NOT included
        because the sentence embeddings are already cached.
        """
        self.sync()
        t0 = time.perf_counter()
        pixels = self.processor(images=pil_image, return_tensors="pt")["pixel_values"]
        pixels = pixels.to(self.device, dtype=self.dtype)
        image = _embedding_tensor(self.model.get_image_features(pixel_values=pixels), "image")
        image = image / image.norm(dim=-1, keepdim=True)
        self.sync()
        t1 = time.perf_counter()

        cosine = (image @ text_embeddings.T)[0].float()          # one value per sentence
        scale = self.model.logit_scale.exp().float()              # CLIP's learned scale (=100)
        relative = (cosine * scale).softmax(dim=-1)               # sums to 1 over candidates
        top = torch.topk(cosine, k=min(k, cosine.numel()))
        indices = top.indices.tolist()
        cos_values = top.values.tolist()
        rel_values = relative[top.indices].tolist()
        self.sync()
        t2 = time.perf_counter()
        return {"idx": indices, "cos": cos_values, "rel": rel_values,
                "encode_s": t1 - t0, "rank_s": t2 - t1, "total_s": t2 - t0}


# ---------------------------------------------------------------------------
# Background threads: worker (AI jobs), camera, memory sampler
# ---------------------------------------------------------------------------
class Worker(threading.Thread):
    """
    ONE background thread runs every slow AI job (load model, encode sentences,
    name an image, benchmark), one at a time. That means:
      - the window never freezes, and
      - Auto mode can never start overlapping inference jobs.
    Results go back to the window through ui_queue (Tkinter is not thread-safe).
    """

    def __init__(self, ui_queue):
        super().__init__(daemon=True)
        self.jobs = queue.Queue()
        self.ui_queue = ui_queue
        self.busy = False
        self.current = ""

    def submit(self, name, function):
        self.jobs.put((name, function))

    def idle(self):
        return not self.busy and self.jobs.empty()

    def run(self):
        while True:
            item = self.jobs.get()
            if item is None:
                return
            name, function = item
            self.busy, self.current = True, name
            try:
                function()
            except Exception as error:    # never let one failed job kill the worker
                self.ui_queue.put(("error", f"{name} failed: {friendly_error(error)}",
                                   traceback.format_exc()))
            finally:
                self.busy, self.current = False, ""
                self.ui_queue.put(("job_done", name))


class Camera:
    """Reads frames continuously; keeps ONLY the newest one (no growing queue)."""

    def __init__(self, index):
        self.index = index
        self.capture = None
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.running = False
        self.error = None
        self.opened = False

    def start(self):
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _open(self):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            capture = cv2.VideoCapture(self.index, backend)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
                ok, frame = capture.read()
                if ok and frame is not None:
                    return capture
            capture.release()
        return None

    def _run(self):
        self.capture = self._open()
        if self.capture is None:
            self.error = (f"Could not open webcam #{self.index}.\n\n"
                          "• Close Zoom, Teams, the Camera app or any program using it\n"
                          "• Windows Settings → Privacy & security → Camera → allow desktop apps\n"
                          "• For a USB webcam, set CAMERA_INDEX = 1 at the top of the code")
            return
        self.opened = True
        failures = 0
        while self.running:
            ok, frame = self.capture.read()
            if ok and frame is not None:
                failures = 0
                with self.lock:
                    self.frame = frame
                    self.frame_id += 1
            else:
                failures += 1
                if failures > 200:
                    self.error = "The webcam stopped sending frames. Reconnect it and restart."
                    break
                time.sleep(0.01)
        self.capture.release()

    def latest(self):
        """Return (frame_id, copy of the newest frame) or (id, None)."""
        with self.lock:
            if self.frame is None:
                return self.frame_id, None
            return self.frame_id, self.frame.copy()

    def stop(self):
        self.running = False


class MemorySampler(threading.Thread):
    """Samples this process's RSS every 50 ms to find the peak during one benchmark test."""

    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.interval = interval
        self.process = psutil.Process()
        self.peak_mb = self.process.memory_info().rss / MB
        self.stop_event = threading.Event()

    def run(self):
        while not self.stop_event.wait(self.interval):
            self.peak_mb = max(self.peak_mb, self.process.memory_info().rss / MB)

    def stop(self):
        self.peak_mb = max(self.peak_mb, self.process.memory_info().rss / MB)
        self.stop_event.set()


# ---------------------------------------------------------------------------
# CSV columns
# ---------------------------------------------------------------------------
BENCH_FIELDS = [
    "run_id", "timestamp", "model", "model_id", "device", "device_name", "word_level",
    "candidate_sentences", "model_load_s", "model_load_note", "sentence_prep_s",
    "name_first_s", "name_median_s", "name_runs", "image_encode_median_s",
    "ranking_median_s", "rss_after_mb", "sampled_peak_rss_mb", "process_peak_wset_mb",
    "gpu_alloc_mb", "gpu_peak_mb", "system_ram_available_mb", "top1_sentence",
    "top1_clip_score", "status", "error",
]
MEASURE_FIELDS = [
    "timestamp", "model", "device", "device_name", "word_level", "candidate_sentences",
    "model_load_s", "model_load_note", "sentence_prep_s", "name_s", "image_encode_s",
    "ranking_s", "rss_mb", "process_peak_wset_mb", "gpu_alloc_mb", "gpu_peak_mb",
    "auto_images_per_s", "answer", "top1_clip_score",
]


# ---------------------------------------------------------------------------
# The application window
# ---------------------------------------------------------------------------
class App:
    def __init__(self, root):
        self.root = root
        self.ui_queue = queue.Queue()
        self.engine = ClipEngine()
        self.worker = Worker(self.ui_queue)
        self.camera = Camera(CAMERA_INDEX)
        self.process = psutil.Process()
        self.cache = {}            # level -> {"cands", "emb", "prep_s"}; worker thread only

        self.words, startup_messages = load_all_words()
        self.cuda_ok = torch.cuda.is_available()

        # Tkinter variables
        self.model_var = tk.StringVar(value=SMALL_MODEL)
        self.device_var = tk.StringVar(value=GPU_LABEL if self.cuda_ok else CPU_LABEL)
        self.level_var = tk.IntVar(value=DEFAULT_LEVEL)
        self.weak_var = tk.DoubleVar(value=DEFAULT_WEAK_SCORE)
        self.margin_var = tk.DoubleVar(value=DEFAULT_MARGIN)
        self.status_var = tk.StringVar(value="Initializing application…")

        # State that only the window (main thread) uses
        self.loaded_model = None
        self.loaded_device = None
        self.loaded_device_name = ""
        self.model_load_s = None
        self.model_load_note = ""
        self.prepared = {}         # level -> (count, prep_s) for the loaded model
        self.last_result = None
        self.auto_on = False
        self.auto_times = deque(maxlen=10)
        self.last_auto_submit = 0.0
        self.bench_running = False
        self.bench_cancel = threading.Event()
        self.busy_text = None
        self.busy_t0 = 0.0
        self.shown_frame_id = -1
        self.camera_state = None
        self.photo = None

        self._build_ui()
        self.root.bind("<KeyPress>", self.on_key)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.worker.start()
        self.camera.start()
        self.update_counts()
        if startup_messages:
            print("Word files:", "; ".join(startup_messages))
        self.request_model_load()
        self.root.after(15, self.tick)
        self.root.after(500, self.update_memory_panel)

    # ----------------------------------------------------------------- layout
    def _build_ui(self):
        root = self.root
        root.title("What Am I Holding? — ENGR-126 Project 12")
        root.geometry("1420x880")
        root.minsize(1050, 640)
        style = ttk.Style()
        style.configure("Small.TLabel", font=("Segoe UI", 8))
        style.configure("Bold.TLabel", font=("Segoe UI", 9, "bold"))
        style.configure("Big.TButton", font=("Segoe UI", 10, "bold"))

        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        # LEFT: camera. place() + propagate(False) stop the image from resizing its container.
        self.cam_frame = tk.Frame(root, bg="black")
        self.cam_frame.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=(8, 4))
        self.cam_frame.grid_propagate(False)
        self.cam_label = tk.Label(self.cam_frame, bg="black", fg="white",
                                  font=("Segoe UI", 12), text="Opening webcam…",
                                  justify="left", wraplength=640)
        self.cam_label.place(relx=0, rely=0, relwidth=1, relheight=1)

        # RIGHT: scrollable control panel
        right = ttk.Frame(root)
        right.grid(row=0, column=1, sticky="ns", padx=(4, 8), pady=(8, 4))
        right.rowconfigure(0, weight=1)
        canvas = tk.Canvas(right, width=470, highlightthickness=0)
        scrollbar = ttk.Scrollbar(right, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky="ns")
        scrollbar.grid(row=0, column=1, sticky="ns")
        panel = ttk.Frame(canvas, padding=(2, 0, 10, 8))
        window_id = canvas.create_window((0, 0), window=panel, anchor="nw")
        panel.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window_id, width=e.width))
        root.bind_all("<MouseWheel>",
                      lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))

        self._build_model_section(panel)
        self._build_words_section(panel)
        self._build_controls_section(panel)
        self._build_answer_section(panel)
        self._build_top5_section(panel)
        self._build_performance_section(panel)

        # BOTTOM: status line + progress bar
        bar = ttk.Frame(root, padding=(8, 2, 8, 6))
        bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        bar.columnconfigure(0, weight=1)
        self.status_label = tk.Label(bar, textvariable=self.status_var, anchor="w",
                                     font=("Segoe UI", 10))
        self.status_label.grid(row=0, column=0, sticky="ew")
        self.status_normal_fg = self.status_label.cget("fg")
        self.progress = ttk.Progressbar(bar, length=280, mode="determinate", maximum=100)
        self.progress.grid(row=0, column=1, padx=(8, 0))

    def _section(self, parent, title):
        frame = ttk.LabelFrame(parent, text=title, padding=8)
        frame.pack(fill="x", pady=4)
        return frame

    def _build_model_section(self, panel):
        f = self._section(panel, "1 · Model")
        for name in MODEL_NAMES:
            ttk.Radiobutton(f, text=f"{name}   {MODELS[name]['params']}", value=name,
                            variable=self.model_var, command=self.on_model_change
                            ).pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="Device:").pack(side="left")
        devices = [GPU_LABEL, CPU_LABEL] if self.cuda_ok else [CPU_LABEL]
        combo = ttk.Combobox(row, textvariable=self.device_var, values=devices,
                             state="readonly", width=12)
        combo.pack(side="left", padx=4)
        combo.bind("<<ComboboxSelected>>", lambda e: self.on_model_change())
        if not self.cuda_ok:
            ttk.Label(row, text="(CUDA not available)", style="Small.TLabel").pack(side="left")
        self.loaded_label = ttk.Label(f, text="Loaded: nothing yet", style="Bold.TLabel")
        self.loaded_label.pack(anchor="w", pady=(4, 0))
        ttk.Label(f, style="Small.TLabel", wraplength=430, text=(
            "Large CLIP is a ≈1.7 GB first-time download and needs several GB more memory. "
            "It is slower but usually more accurate.")).pack(anchor="w")

    def _build_words_section(self, panel):
        f = self._section(panel, "2 · Word Combination Level")
        for i, level in enumerate(LEVELS):
            ttk.Radiobutton(f, text=f"{i + 1}.  {level}", value=i, variable=self.level_var,
                            command=self.on_level_change).pack(anchor="w")
        self.count_label = ttk.Label(f, text="", style="Bold.TLabel", wraplength=430)
        self.count_label.pack(anchor="w", pady=(4, 2))
        row = ttk.Frame(f)
        row.pack(fill="x")
        ttk.Button(row, text="Prepare / Rebuild sentences",
                   command=self.rebuild_sentences).pack(side="left")
        ttk.Button(row, text="Open word files folder",
                   command=self.open_word_folder).pack(side="left", padx=6)

    def _build_controls_section(self, panel):
        f = self._section(panel, "3 · Identification")
        row1 = ttk.Frame(f)
        row1.pack(fill="x")
        ttk.Button(row1, text="📷 Name It (N)", style="Big.TButton",
                   command=self.name_it).pack(side="left", fill="x", expand=True)
        self.auto_button = ttk.Button(row1, text="▶ Auto (A)", command=self.toggle_auto)
        self.auto_button.pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(row1, text="⟳ Reload Words (R)",
                   command=self.reload_words).pack(side="left", fill="x", expand=True)
        row2 = ttk.Frame(f)
        row2.pack(fill="x", pady=(4, 0))
        self.bench_button = ttk.Button(row2, text="⏱ Run Benchmark", command=self.toggle_benchmark)
        self.bench_button.pack(side="left", fill="x", expand=True)
        ttk.Button(row2, text="💾 Save Measurement",
                   command=self.save_measurement).pack(side="left", fill="x", expand=True, padx=(4, 0))
        ttk.Label(f, style="Small.TLabel", text=(
            "Keys:  N name it · A auto on/off · R reload words · 1/2/3 word level · "
            "M switch model")).pack(anchor="w", pady=(4, 0))

    def _build_answer_section(self, panel):
        f = self._section(panel, "4 · Answer")
        self.answer_label = tk.Label(f, text="Press Name It to identify what you're holding.",
                                     font=("Segoe UI", 15, "bold"), wraplength=440,
                                     justify="left", anchor="w")
        self.answer_label.pack(fill="x")
        self.answer_detail = ttk.Label(f, text="", style="Small.TLabel", wraplength=440)
        self.answer_detail.pack(anchor="w", pady=(2, 6))

        ttk.Label(f, text="“I'm not sure” rule", style="Bold.TLabel").pack(anchor="w")
        self.weak_text = ttk.Label(f, style="Small.TLabel")
        self.weak_text.pack(anchor="w")
        ttk.Scale(f, from_=10, to=35, variable=self.weak_var,
                  command=lambda v: self.on_threshold_change()).pack(fill="x")
        self.margin_text = ttk.Label(f, style="Small.TLabel")
        self.margin_text.pack(anchor="w")
        ttk.Scale(f, from_=0.0, to=3.0, variable=self.margin_var,
                  command=lambda v: self.on_threshold_change()).pack(fill="x")
        self._update_threshold_text()

    def _build_top5_section(self, panel):
        f = self._section(panel, "5 · Top Five Guesses")
        self.top_rows = []
        for rank in range(5):
            row = ttk.Frame(f)
            row.pack(fill="x", pady=2)
            sentence = tk.Label(row, text=f"#{rank + 1}  —", anchor="w", justify="left",
                                wraplength=440, font=("Segoe UI", 10, "bold" if rank == 0 else "normal"))
            sentence.pack(fill="x")
            line = ttk.Frame(row)
            line.pack(fill="x")
            bar = ttk.Progressbar(line, length=190, maximum=100, mode="determinate")
            bar.pack(side="left")
            score = ttk.Label(line, text="", style="Small.TLabel")
            score.pack(side="left", padx=6)
            self.top_rows.append((sentence, bar, score))
        ttk.Label(f, style="Small.TLabel", wraplength=440, text=(
            "CLIP score = 100 × cosine similarity between the image and the sentence. "
            "Relative match = softmax over the current candidate list only. It shows how "
            "strongly CLIP prefers one sentence over the others. It is NOT the probability "
            "that the guess is correct, and bars shrink when there are many candidates.")
                  ).pack(anchor="w", pady=(4, 0))

    def _build_performance_section(self, panel):
        f = self._section(panel, "6 · Laptop Performance")
        self.perf = {}
        rows = [
            ("model", "Model"), ("device", "Device"), ("load", "Model loading time"),
            ("count", "Candidate sentences"), ("prep", "Sentence preparation"),
            ("name", "Naming time (last image)"), ("rss", "Process memory (RSS now)"),
            ("peak", "Peak process memory"), ("gpu", "GPU memory (alloc / peak)"),
            ("rate", "Auto rate"),
        ]
        for i, (key, label) in enumerate(rows):
            ttk.Label(f, text=label + ":").grid(row=i, column=0, sticky="w")
            value = ttk.Label(f, text="—", style="Bold.TLabel", wraplength=230)
            value.grid(row=i, column=1, sticky="w", padx=(8, 0))
            self.perf[key] = value
        ttk.Label(f, style="Small.TLabel", wraplength=440, text=(
            "Preparation = building + encoding all sentences. Naming = image preprocessing + "
            "image encoder + similarity ranking (sentences already cached). RSS is this "
            "program's RAM, not the whole system. Peak is the Windows peak working set "
            "since the program started.")).grid(row=len(rows), column=0, columnspan=2,
                                                 sticky="w", pady=(4, 0))

    # ------------------------------------------------------------ main loop
    def post(self, *message):
        """Called from the worker thread to send a message to the window."""
        self.ui_queue.put(message)

    def tick(self):
        """Runs ~60 times a second on the main thread: messages, camera, Auto mode."""
        self.process_messages()
        self.update_camera_view()
        if self.busy_text:
            self.status_var.set(f"{self.busy_text}  ({time.perf_counter() - self.busy_t0:.1f} s)")
        self.maybe_run_auto()
        self.root.after(15, self.tick)

    def process_messages(self):
        for _ in range(200):
            try:
                message = self.ui_queue.get_nowait()
            except queue.Empty:
                return
            handler = getattr(self, "on_msg_" + message[0], None)
            if handler:
                handler(*message[1:])

    def update_camera_view(self):
        if self.camera.error and self.camera_state != "error":
            self.camera_state = "error"
            self.cam_label.configure(image="", text=self.camera.error)
            self.set_status("Webcam error - see the message on the left.", error=True)
            return
        if self.camera.opened and self.camera_state is None:
            self.camera_state = "open"
        if self.camera.frame_id == self.shown_frame_id:
            return                      # no new frame yet - skip the copy
        frame_id, frame = self.camera.latest()
        if frame is None:
            return
        width, height = self.cam_frame.winfo_width(), self.cam_frame.winfo_height()
        if width < 20 or height < 20:
            return
        self.shown_frame_id = frame_id
        frame_h, frame_w = frame.shape[:2]
        scale = min(width / frame_w, height / frame_h)
        size = (max(1, int(frame_w * scale)), max(1, int(frame_h * scale)))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        frame = cv2.flip(frame, 1)      # mirror the DISPLAY only (like a selfie camera)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.cam_label.configure(image=self.photo, text="")

    def maybe_run_auto(self):
        if not self.auto_on or self.bench_running or not self.worker.idle():
            return
        level = self.level_var.get()
        if level not in self.prepared:
            return
        if time.perf_counter() - self.last_auto_submit < AUTO_MIN_INTERVAL_S:
            return
        _, frame = self.camera.latest()
        if frame is None:
            return
        self.last_auto_submit = time.perf_counter()
        self.worker.submit("Auto identification", lambda: self.job_name(frame, level, True))

    # -------------------------------------------------------- status helpers
    def set_status(self, text, error=False):
        self.busy_text = None
        self.status_var.set(text)
        self.status_label.configure(fg="#b00020" if error else self.status_normal_fg)

    def set_busy(self, text):
        self.busy_text = text
        self.busy_t0 = time.perf_counter()
        self.status_label.configure(fg=self.status_normal_fg)
        self.status_var.set(text)

    # --------------------------------------------------- worker -> window
    def on_msg_status(self, text):
        self.set_status(text)

    def on_msg_busy(self, text):
        self.set_busy(text)

    def on_msg_progress(self, mode, value=0.0):
        if mode == "indeterminate":
            self.progress.configure(mode="indeterminate")
            self.progress.start(12)
        elif mode == "determinate":
            self.progress.stop()
            self.progress.configure(mode="determinate", value=value)
        else:
            self.progress.stop()
            self.progress.configure(mode="determinate", value=0)

    def on_msg_model_loaded(self, info):
        self.loaded_model, self.loaded_device = info["model"], info["device"]
        self.loaded_device_name = info["device_name"]
        self.model_load_s, self.model_load_note = info["load_s"], info["note"]
        self.prepared.clear()
        self.model_var.set(info["model"])
        self.device_var.set(GPU_LABEL if info["device"] == "cuda" else CPU_LABEL)
        self.loaded_label.configure(
            text=f"Loaded: {info['model']} on {info['device'].upper()} in {info['load_s']:.2f} s")
        self.perf["model"].configure(text=info["model"])
        self.perf["device"].configure(text=f"{info['device'].upper()} · {info['device_name']}")
        self.perf["load"].configure(text=f"{info['load_s']:.2f} s ({info['note']})")
        self.perf["prep"].configure(text="—")
        self.set_status(f"{info['model']} loaded in {info['load_s']:.2f} s ({info['note']}).")

    def on_msg_model_failed(self, info):
        self.loaded_model = None
        self.loaded_label.configure(text=f"Loaded: nothing ({info['model']} failed)")
        self.set_status(f"Could not load {info['model']}: {info['error']}", error=True)
        self.on_msg_progress("idle")
        if not self.bench_running:
            messagebox.showwarning("Model did not load",
                                   f"{info['model']} could not be loaded.\n\n{info['error']}")

    def on_msg_prepared(self, info):
        if info["model"] != self.loaded_model:
            return
        self.prepared[info["level"]] = (info["count"], info["prep_s"])
        self.on_msg_progress("idle")
        if info["level"] == self.level_var.get():
            self.show_prepared(info["level"])
            cached = " (already cached)" if info["cached"] else ""
            self.set_status(f"Ready - {info['count']:,} sentences prepared in "
                            f"{info['prep_s']:.2f} s{cached}. Press N to name what you're holding.")

    def on_msg_prep_failed(self, text):
        self.on_msg_progress("idle")
        self.set_status(f"Sentence preparation failed: {text}", error=True)

    def on_msg_result(self, result):
        self.last_result = result
        if result["auto"]:
            self.auto_times.append(time.perf_counter())
        self.render_result()
        self.perf["name"].configure(text=(f"{result['total_s']:.3f} s  (image {result['encode_s']:.3f}"
                                          f" + ranking {result['rank_s']:.3f})"))
        if not result["auto"]:
            self.set_status(f"Named in {result['total_s']:.3f} s. Ready.")
        else:
            self.status_var.set(f"Auto mode: last image named in {result['total_s']:.3f} s")

    def on_msg_name_skipped(self, text):
        self.set_status(text)

    def on_msg_error(self, text, details=""):
        if details:
            print(details)
        self.on_msg_progress("idle")
        self.set_status(text, error=True)
        if self.auto_on:
            self.toggle_auto()

    def on_msg_bench_done(self, info):
        self.bench_running = False
        self.bench_cancel.clear()
        self.bench_button.configure(text="⏱ Run Benchmark")
        self.on_msg_progress("idle")
        lines = "\n".join(info["summary"])
        stopped = f"\n\nStopped early: {info['stop_reason']}" if info["stop_reason"] else ""
        self.set_status(f"Benchmark finished. Results saved to {Path(info['path']).name}")
        messagebox.showinfo("Benchmark finished",
                            f"Results saved to:\n{info['path']}\n\nRun ID: {info['run_id']}\n\n"
                            f"{lines}{stopped}")

    def on_msg_job_done(self, name):
        pass

    # ------------------------------------------------------- user actions
    def device_string(self):
        return "cuda" if self.device_var.get() == GPU_LABEL and self.cuda_ok else "cpu"

    def request_model_load(self):
        if self.auto_on:
            self.toggle_auto()
        model, device, level = self.model_var.get(), self.device_string(), self.level_var.get()
        previous = (self.loaded_model, self.loaded_device)
        words = {k: list(v) for k, v in self.words.items()}
        self.prepared.clear()
        self.worker.submit(f"Loading {model}",
                           lambda: self.job_load(model, device, level, words, previous))

    def on_model_change(self):
        if self.bench_running:
            self.model_var.set(self.loaded_model or SMALL_MODEL)
            self.set_status("The benchmark is running - wait for it or press Cancel Benchmark.")
            return
        if (self.model_var.get(), self.device_string()) == (self.loaded_model, self.loaded_device):
            return
        self.request_model_load()

    def on_level_change(self):
        self.update_counts()
        level = self.level_var.get()
        if level in self.prepared:
            self.show_prepared(level)
            count, prep_s = self.prepared[level]
            self.set_status(f"Ready - {count:,} sentences (prepared earlier in {prep_s:.2f} s).")
            return
        if self.loaded_model is None or self.bench_running:
            return
        words = {k: list(v) for k, v in self.words.items()}
        self.worker.submit("Preparing sentences", lambda: self._prepare(level, words))

    def rebuild_sentences(self):
        if self.bench_running or self.loaded_model is None:
            self.set_status("Load a model first (or wait for the benchmark).")
            return
        level = self.level_var.get()
        self.prepared.pop(level, None)
        words = {k: list(v) for k, v in self.words.items()}
        self.worker.submit("Rebuilding sentences", lambda: self._prepare(level, words, force=True))

    def reload_words(self):
        """R key: re-read all three files, regenerate sentences, re-encode them."""
        if self.bench_running:
            self.set_status("The benchmark is running - reload words after it finishes.")
            return
        self.words, messages = load_all_words()
        self.prepared.clear()
        self.update_counts()
        note = ("  ·  " + "; ".join(messages)) if messages else ""
        self.set_status(f"Reloaded word files: {len(self.words['objects'])} objects, "
                        f"{len(self.words['colors'])} colors, "
                        f"{len(self.words['actions'])} actions{note}")
        if self.loaded_model is None:
            return
        level = self.level_var.get()
        words = {k: list(v) for k, v in self.words.items()}
        self.worker.submit("Reloading words", lambda: self.job_reload(level, words))

    def name_it(self):
        if self.bench_running:
            self.set_status("The benchmark is running.")
            return
        _, frame = self.camera.latest()
        if frame is None:
            self.set_status("No camera image available yet.", error=True)
            return
        level = self.level_var.get()
        if self.loaded_model is None:
            self.set_status("No model is loaded yet - please wait.")
            return
        if level not in self.prepared:
            self.set_status("Sentences for this level are still being prepared - please wait.")
            return
        if not self.worker.idle():
            self.set_status(f"Busy ({self.worker.current}) - try again in a moment.")
            return
        self.set_busy("Naming the current image…")
        self.worker.submit("Name It", lambda: self.job_name(frame, level, False))

    def toggle_auto(self):
        if self.auto_on:
            self.auto_on = False
            self.auto_button.configure(text="▶ Auto (A)")
            self.set_status("Auto mode stopped.")
            return
        if self.bench_running:
            return
        if self.loaded_model is None or self.level_var.get() not in self.prepared:
            self.set_status("Wait until the model and sentences are ready, then start Auto.")
            return
        self.auto_on = True
        self.auto_times.clear()
        self.auto_button.configure(text="■ Stop Auto (A)")
        self.set_status("Auto mode on - naming frames as fast as the laptop allows.")

    def toggle_benchmark(self):
        if self.bench_running:
            self.bench_cancel.set()
            self.set_status("Cancelling the benchmark after the current step…")
            return
        _, frame = self.camera.latest()
        if frame is None:
            self.set_status("The benchmark needs a webcam image.", error=True)
            return
        if not messagebox.askyesno(
                "Run Benchmark",
                "This captures ONE test image now (hold an object up!) and runs 6 tests:\n"
                "Small and Large CLIP × 3 word levels.\n\n"
                "Both models are loaded, so the first run may download Large CLIP (≈1.7 GB). "
                "It can take a few minutes. Continue?"):
            return
        if self.auto_on:
            self.toggle_auto()
        _, frame = self.camera.latest()   # take the picture right after the user clicks Yes
        self.bench_running = True
        self.bench_cancel.clear()
        self.bench_button.configure(text="✖ Cancel Benchmark")
        restore = {"model": self.loaded_model or SMALL_MODEL,
                   "device": self.loaded_device or self.device_string(),
                   "level": self.level_var.get()}
        words = {k: list(v) for k, v in self.words.items()}
        self.worker.submit("Benchmark", lambda: self.job_benchmark(frame, words, restore))
        self.set_status("Benchmark queued…")

    def save_measurement(self):
        """Append the current numbers on screen to performance_log.csv."""
        result = self.last_result
        if result is None or self.loaded_model is None:
            self.set_status("Name an image first, then save the measurement.")
            return
        rss, peak = process_memory_mb(self.process)
        gpu_now, gpu_peak = gpu_memory_mb()
        count, prep_s = self.prepared.get(result["level"], (result["count"], None))
        answer, _ = decide_answer(result["top"], self.weak_var.get(), self.margin_var.get())
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": result["model"], "device": result["device"],
            "device_name": self.loaded_device_name, "word_level": LEVELS[result["level"]],
            "candidate_sentences": count, "model_load_s": round4(self.model_load_s),
            "model_load_note": self.model_load_note, "sentence_prep_s": round4(prep_s),
            "name_s": round4(result["total_s"]), "image_encode_s": round4(result["encode_s"]),
            "ranking_s": round4(result["rank_s"]), "rss_mb": round(rss, 1),
            "process_peak_wset_mb": round(peak, 1) if peak else "",
            "gpu_alloc_mb": round(gpu_now, 1) if gpu_now is not None else "",
            "gpu_peak_mb": round(gpu_peak, 1) if gpu_peak is not None else "",
            "auto_images_per_s": self.auto_rate_text(numeric=True),
            "answer": answer, "top1_clip_score": round(result["top"][0]["score"], 2),
        }
        try:
            path = append_csv(MEASUREMENT_CSV, MEASURE_FIELDS, [row])
            self.set_status(f"Measurement saved to {path.name}")
        except OSError as error:
            self.set_status(f"Could not save measurement: {error}", error=True)

    def open_word_folder(self):
        try:
            if os.name == "nt":
                os.startfile(APP_DIR)
            else:
                self.set_status(f"Word files are in {APP_DIR}")
        except OSError as error:
            self.set_status(f"Could not open the folder: {error}", error=True)

    def on_threshold_change(self):
        self._update_threshold_text()
        if self.last_result:
            self.render_result()

    def on_key(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        key = event.keysym.lower()
        if key == "n":
            self.name_it()
        elif key == "a":
            self.toggle_auto()
        elif key == "r":
            self.reload_words()
        elif key == "m":
            self.model_var.set(LARGE_MODEL if self.model_var.get() == SMALL_MODEL else SMALL_MODEL)
            self.on_model_change()
        elif key in ("1", "2", "3"):
            self.level_var.set(int(key) - 1)
            self.on_level_change()

    def on_close(self):
        self.auto_on = False
        self.bench_cancel.set()
        self.camera.stop()
        self.worker.jobs.put(None)
        self.root.after(150, self.root.destroy)   # give the camera thread time to release

    # ------------------------------------------------------- display helpers
    def update_counts(self):
        count, text = describe_count(self.words, self.level_var.get())
        self.count_label.configure(text=text if count else f"0 sentences - {text}")
        self.perf["count"].configure(text=f"{count:,}")

    def show_prepared(self, level):
        count, prep_s = self.prepared[level]
        self.perf["count"].configure(text=f"{count:,}  ({LEVELS[level]})")
        self.perf["prep"].configure(text=f"{prep_s:.2f} s for {count:,} sentences")

    def _update_threshold_text(self):
        self.weak_text.configure(text=(
            f"Weak-evidence limit: best CLIP score below {self.weak_var.get():.1f} → "
            "“I'm not sure what you're holding.”"))
        self.margin_text.configure(text=(
            f"Close-call limit: #1 beats #2 by less than {self.margin_var.get():.2f} → "
            "“I'm not sure… maybe A or B.”"))

    def render_result(self):
        result = self.last_result
        top = result["top"]
        answer, kind = decide_answer(top, self.weak_var.get(), self.margin_var.get())
        self.answer_label.configure(text=answer,
                                    fg={"confident": "#1b5e20"}.get(kind, "#b45309"))
        why = {"confident": "", "weak": " · best score is below the weak-evidence limit",
               "close": " · #1 and #2 are too close to call"}[kind]
        self.answer_detail.configure(text=(
            f"Named in {result['total_s']:.3f} s · {result['model']} on "
            f"{result['device'].upper()} · {result['count']:,} candidates · "
            f"{LEVELS[result['level']]}{why}"))
        for rank, (sentence_label, bar, score_label) in enumerate(self.top_rows):
            if rank < len(top):
                item = top[rank]
                lead = "  (top match, not a certainty)" if rank == 0 else ""
                sentence_label.configure(text=f"#{rank + 1}  {item['sentence']}{lead}")
                bar.configure(value=item["rel"] * 100)
                score_label.configure(text=f"CLIP score {item['score']:.2f} · "
                                           f"relative match {item['rel'] * 100:.1f}%")
            else:
                sentence_label.configure(text=f"#{rank + 1}  —")
                bar.configure(value=0)
                score_label.configure(text="")

    def auto_rate_text(self, numeric=False):
        if len(self.auto_times) < 2:
            return "" if numeric else "—"
        rate = (len(self.auto_times) - 1) / max(1e-6, self.auto_times[-1] - self.auto_times[0])
        return round(rate, 2) if numeric else f"{rate:.2f} images/s (last {len(self.auto_times)})"

    def update_memory_panel(self):
        try:
            rss, peak = process_memory_mb(self.process)
            self.perf["rss"].configure(text=f"{rss:,.0f} MB")
            self.perf["peak"].configure(text=f"{peak:,.0f} MB (since start)" if peak else "n/a")
            if self.loaded_device == "cuda":
                gpu_now, gpu_peak = gpu_memory_mb()
                if gpu_now is not None:
                    self.perf["gpu"].configure(text=f"{gpu_now:,.0f} / {gpu_peak:,.0f} MB")
            else:
                self.perf["gpu"].configure(text="not in use")
            self.perf["rate"].configure(text=self.auto_rate_text() if self.auto_on else "Auto is off")
        except (psutil.Error, RuntimeError):
            pass
        self.root.after(500, self.update_memory_panel)

    # ------------------------------------------------- jobs (worker thread)
    def job_load(self, model, device, level, words, previous):
        self.post("progress", "indeterminate")
        self.post("busy", f"Loading {model} on {device.upper()}…")
        try:
            info = self.engine.load(model, device, lambda text: self.post("busy", text))
        except Exception as error:
            self.cache.clear()
            self.post("model_failed", {"model": model, "error": friendly_error(error)})
            prev_model, prev_device = previous
            if prev_model and (prev_model, prev_device) != (model, device):
                # Tell the user clearly - never switch models silently.
                self.post("progress", "indeterminate")
                self.post("busy", f"{model} failed - re-loading {prev_model} so the app keeps working…")
                try:
                    info = self.engine.load(prev_model, prev_device, lambda text: None)
                    self.post("model_loaded", info)
                    self._prepare(level, words)
                    self.post("status", f"{model} could not load. Restored {prev_model}.")
                except Exception as second_error:
                    self.post("model_failed", {"model": prev_model,
                                               "error": friendly_error(second_error)})
            self.post("progress", "idle")
            return
        self.cache.clear()
        self.post("model_loaded", info)
        self._prepare(level, words)

    def _prepare(self, level, words, force=False):
        """Generate the candidate sentences for a level and cache their embeddings."""
        if self.engine.model is None:
            self.post("status", "No model loaded.")
            return
        if not force and level in self.cache:
            entry = self.cache[level]
            self.post("prepared", {"level": level, "count": len(entry["cands"]),
                                   "prep_s": entry["prep_s"], "cached": True,
                                   "model": self.engine.model_name})
            return
        self.cache.pop(level, None)
        self.engine.sync()
        start = time.perf_counter()
        try:
            candidates = generate_candidates(words, level)
        except ValueError as error:
            self.post("prep_failed", str(error))
            return
        total = len(candidates)
        self.post("progress", "determinate", 0)
        self.post("status", f"Preparing {total:,} sentences for '{LEVELS[level]}'…")

        def progress(done, count):
            elapsed = time.perf_counter() - start
            self.post("progress", "determinate", 100 * done / count)
            self.post("status", f"Encoding candidate sentences: {done:,} / {count:,}  ({elapsed:.1f} s)")

        try:
            embeddings = self.engine.encode_texts([c[0] for c in candidates], progress)
        except Exception as error:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.post("prep_failed", friendly_error(error))
            return
        prep_seconds = time.perf_counter() - start
        self.cache[level] = {"cands": candidates, "emb": embeddings, "prep_s": prep_seconds}
        self.post("prepared", {"level": level, "count": total, "prep_s": prep_seconds,
                               "cached": False, "model": self.engine.model_name})

    def job_reload(self, level, words):
        self.cache.clear()            # every level's sentences are now out of date
        self._prepare(level, words, force=True)

    def job_name(self, frame_bgr, level, auto):
        entry = self.cache.get(level)
        if entry is None or self.engine.model is None:
            self.post("name_skipped", "Sentences are not prepared yet - please wait.")
            return
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        result = self.engine.name_image(image, entry["emb"])
        top = []
        for index, cosine, relative in zip(result["idx"], result["cos"], result["rel"]):
            sentence, phrase = entry["cands"][index]
            top.append({"sentence": sentence, "np": phrase, "score": 100 * cosine, "rel": relative})
        self.post("result", {
            "top": top, "total_s": result["total_s"], "encode_s": result["encode_s"],
            "rank_s": result["rank_s"], "count": len(entry["cands"]), "level": level,
            "model": self.engine.model_name, "device": self.engine.device, "auto": auto})

    def job_benchmark(self, frame_bgr, words, restore):
        """
        Controlled benchmark: the SAME captured image for every configuration.
        For each model: load it once (timed), then for each word level:
        encode all sentences (timed, never reused from cache), name the image
        once cold + BENCH_NAME_RUNS more times (median reported).
        """
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        csv_path = BENCHMARK_CSV
        try:
            cv2.imwrite(str(BENCHMARK_IMAGE), frame_bgr)
        except cv2.error:
            pass
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        device = restore["device"]
        device_name = device_description(device)
        total = len(MODEL_NAMES) * len(LEVELS)
        done, stop_reason, summary, attempted = 0, "", [], set()

        def base_row(model_name, level):
            return {"run_id": run_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "model": model_name, "model_id": MODELS[model_name]["repo"],
                    "device": device, "device_name": device_name, "word_level": LEVELS[level]}

        def save(row):
            nonlocal csv_path, done
            csv_path = append_csv(csv_path, BENCH_FIELDS, [row])
            done += 1
            self.post("progress", "determinate", 100 * done / total)
            short = row["model"].split(" (")[0]
            timing = (f" · prep {row['sentence_prep_s']} s · name {row['name_median_s']} s"
                      if row.get("status") == "OK" else f" · {row.get('error', '')}")
            summary.append(f"{short} · {row['word_level']}: {row['status']}{timing}")

        self.post("progress", "determinate", 0)
        for model_name in MODEL_NAMES:
            if stop_reason:
                break
            if self.bench_cancel.is_set():
                stop_reason = "cancelled by user"
                break
            self.post("busy", f"Benchmark {done + 1}/{total}: loading {model_name}…")
            self.cache.clear()
            try:
                info = self.engine.load(model_name, device,
                                        lambda text: self.post("busy", "Benchmark: " + text))
                self.post("model_loaded", info)
            except Exception as error:
                for level in range(len(LEVELS)):
                    attempted.add((model_name, level))
                    row = base_row(model_name, level)
                    row.update(status="FAILED (model load)", error=friendly_error(error),
                               system_ram_available_mb=round(ram_available_mb()))
                    save(row)
                if is_memory_error(error) and ram_available_mb() < LOW_MEMORY_LIMIT_MB:
                    stop_reason = "system RAM is nearly full"
                continue

            for level in range(len(LEVELS)):
                if self.bench_cancel.is_set():
                    stop_reason = "cancelled by user"
                    break
                if ram_available_mb() < LOW_MEMORY_LIMIT_MB:
                    stop_reason = f"only {ram_available_mb():,.0f} MB of system RAM left"
                    break
                attempted.add((model_name, level))
                row = base_row(model_name, level)
                row.update(model_load_s=round4(info["load_s"]), model_load_note=info["note"])
                label = f"Benchmark {done + 1}/{total}: {model_name.split(' (')[0]} · {LEVELS[level]}"
                sampler = MemorySampler()
                sampler.start()
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                embeddings = None
                try:
                    self.engine.sync()
                    start = time.perf_counter()
                    candidates = generate_candidates(words, level)
                    row["candidate_sentences"] = len(candidates)

                    def progress(d, t, start=start, label=label):
                        self.post("status", f"{label}: encoding {d:,} / {t:,} sentences "
                                            f"({time.perf_counter() - start:.1f} s)")

                    embeddings = self.engine.encode_texts([c[0] for c in candidates],
                                                          progress, self.bench_cancel)
                    row["sentence_prep_s"] = round4(time.perf_counter() - start)
                    self.post("status", f"{label}: naming the test image…")
                    first = self.engine.name_image(image, embeddings)
                    runs = [self.engine.name_image(image, embeddings) for _ in range(BENCH_NAME_RUNS)]
                    row.update(
                        name_first_s=round4(first["total_s"]),
                        name_median_s=round4(statistics.median(r["total_s"] for r in runs)),
                        name_runs=BENCH_NAME_RUNS,
                        image_encode_median_s=round4(statistics.median(r["encode_s"] for r in runs)),
                        ranking_median_s=round4(statistics.median(r["rank_s"] for r in runs)),
                        top1_sentence=candidates[first["idx"][0]][0],
                        top1_clip_score=round(100 * first["cos"][0], 2),
                        rss_after_mb=round(process_memory_mb(self.process)[0], 1),
                        status="OK")
                except Cancelled:
                    row.update(status="CANCELLED", error="cancelled by user")
                    stop_reason = "cancelled by user"
                except Exception as error:
                    row.update(status="FAILED", error=friendly_error(error))
                    if is_memory_error(error):
                        stop_reason = "ran out of memory - stopped safely"
                finally:
                    sampler.stop()
                    embeddings = None
                    gc.collect()
                    if device == "cuda":
                        gpu_now, gpu_peak = gpu_memory_mb()
                        row.update(gpu_alloc_mb=round(gpu_now, 1) if gpu_now is not None else "",
                                   gpu_peak_mb=round(gpu_peak, 1) if gpu_peak is not None else "")
                        torch.cuda.empty_cache()
                    rss, peak = process_memory_mb(self.process)
                    row.setdefault("rss_after_mb", round(rss, 1))
                    row.update(sampled_peak_rss_mb=round(sampler.peak_mb, 1),
                               process_peak_wset_mb=round(peak, 1) if peak else "",
                               system_ram_available_mb=round(ram_available_mb()))
                save(row)
                if stop_reason:
                    break

        # Record every configuration that never ran, so the CSV is honest and complete.
        if stop_reason:
            for model_name in MODEL_NAMES:
                for level in range(len(LEVELS)):
                    if (model_name, level) not in attempted:
                        row = base_row(model_name, level)
                        row.update(status="NOT RUN", error=stop_reason)
                        save(row)

        # Put the user's original model and word level back.
        self.cache.clear()
        self.post("progress", "indeterminate")
        self.post("busy", f"Benchmark done - restoring {restore['model']}…")
        try:
            info = self.engine.load(restore["model"], restore["device"], lambda text: None)
            self.post("model_loaded", info)
            self._prepare(restore["level"], words)
        except Exception as error:
            self.post("model_failed", {"model": restore["model"], "error": friendly_error(error)})
        self.post("bench_done", {"path": str(csv_path), "stop_reason": stop_reason,
                                 "summary": summary, "run_id": run_id})


# ---------------------------------------------------------------------------
# Start the program
# ---------------------------------------------------------------------------
def main():
    print(f"Python {sys.version.split()[0]} · PyTorch {torch.__version__} · "
          f"CUDA available: {torch.cuda.is_available()}")
    print(f"Word files folder: {APP_DIR}")
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
