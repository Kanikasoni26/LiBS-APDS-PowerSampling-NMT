#!/usr/bin/env python3
"""
LiBS / APDS / Power Sampling - decoding comparison on FLORES-200 (standalone GPU script)
=======================================================================================
Model   : facebook/nllb-200-distilled-600M  (pretrained, inference only)
Methods : Beam Search, LiBS, LiBS + APDS, Beam + APDS, Power Sampling (Alg. 1),
          Power Sampling (tuned), LiBS + APDS (tuned), Power Beam Search (APDS)
Metrics : BLEU, chrF++, TER, off-target rate, speed, bootstrap significance

HOW TO RUN (on a machine with an NVIDIA GPU)
--------------------------------------------
1. Install PyTorch with CUDA once (pick the command for your system at https://pytorch.org), e.g.
       pip install torch --index-url https://download.pytorch.org/whl/cu121
2. Run:
       python run_experiment.py
   Everything else (transformers, sacrebleu, fasttext, FLORES-200, the LID model, NLLB) is
   installed / downloaded automatically on the first run.

USEFUL OPTIONS
       python run_experiment.py --n_samples 200            # only the first 200 sentences
       python run_experiment.py --methods beam,libs,power_beam
       python run_experiment.py --report_only              # just rebuild tables + charts
       python run_experiment.py --src en --tgt hi          # another direction

STOPPING / RESUMING
   * Progress is saved after EVERY sentence in  LiBS_results/checkpoint_<src>-<tgt>_fast.json
   * Press Ctrl+C at any time: the script stops and immediately writes the full results
     (tables, charts, significance) for all sentences finished so far.
   * Run the same command again to continue - finished sentences are never redone.
   * To reuse progress from Colab: download checkpoint_hi-en_fast.json from Google Drive
     (My Drive/LiBS_results) and put it in the LiBS_results folder next to this script
     (the script also looks next to itself, in the current folder and in Downloads).
     At start-up it lists, per method, how many sentences are already done.
"""
import sys, os, subprocess, importlib, argparse, time, json, math, random, glob, tarfile
import urllib.request, shutil, datetime, itertools

# Windows consoles: make printing Hindi text safe
for _st in (sys.stdout, sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ======================================================================
# 0. Command-line options
# ======================================================================
ALL_METHODS = ["beam", "libs", "libs_apds", "beam_apds", "power_sampling",
               "power_sampling_tuned", "libs_apds_tuned", "power_beam"]   # fixed order (used for seeds)
parser = argparse.ArgumentParser(description="FLORES-200 decoding comparison (LiBS / APDS / Power Sampling)")
parser.add_argument("--n_samples", type=int, default=0, help="number of devtest sentences (0 = all 1012)")
parser.add_argument("--src", default="hi", help="source language: hi, en, bn, ta, te")
parser.add_argument("--tgt", default="en", help="target language: hi, en, bn, ta, te")
parser.add_argument("--methods", default=",".join(ALL_METHODS), help="comma-separated list, choose from: " + ",".join(ALL_METHODS))
parser.add_argument("--out_dir", default="LiBS_results", help="folder for checkpoint, tables and charts")
parser.add_argument("--data_dir", default="data", help="folder for FLORES-200 and the LID model")
parser.add_argument("--checkpoint", default="", help="checkpoint file (default: <out_dir>/checkpoint_<src>-<tgt>_fast.json)")
parser.add_argument("--no_fast", action="store_true", help="disable fp16 autocast for the Monte-Carlo parts")
parser.add_argument("--report_only", action="store_true", help="do not translate, only build the report from the checkpoint")
args = parser.parse_args()

N_SAMPLES = args.n_samples if args.n_samples > 0 else 100000
SRC_LANG, TGT_LANG = args.src, args.tgt
METHOD_NAMES = [m.strip() for m in args.methods.split(",") if m.strip()]
_bad = [m for m in METHOD_NAMES if m not in ALL_METHODS]
if _bad:
    sys.exit(f"Unknown method(s) {_bad}. Choose from {ALL_METHODS}")
METHOD_NAMES = [m for m in ALL_METHODS if m in METHOD_NAMES]
FAST_MODE = not args.no_fast
REPORT_ONLY = args.report_only
MODEL_NAME = "facebook/nllb-200-distilled-600M"
SEED = 42

# ---- Method hyper-parameters (identical to the Colab notebook / train.py) ----
NUM_BEAMS = 10
NUM_CANDIDATES = 10
MC_NUM_ROLLOUTS = 3
MC_ROLLOUT_STEPS = 16
MC_POWER_ALPHA = 2.0
APDS_TOP_K = 3
LID_WEIGHT = 0.5
APDS_WEIGHT = 0.5
POWER_ALPHA = 4.0
POWER_TOP_K = 8
POWER_NUM_ROLLOUTS = 8
POWER_ROLLOUT_STEPS = 16
TUNED_ALPHA = 8.0
TUNED_TOP_K = 8
TUNED_NUM_ROLLOUTS = 8
TUNED_ROLLOUT_STEPS = 24
TUNED_NO_REPEAT_NGRAM = 3
TUNED_GREEDY = True
LA_W_MODEL = 1.0
LA_W_APDS = 1.0
LA_W_LID = 1.0
PB_BEAM = 4
PB_ALPHA = 4.0
PB_TOP_K = 4
PB_NUM_ROLLOUTS = 4
PB_ROLLOUT_STEPS = 16
MAX_LENGTH = 128

METHOD_LABELS = {
    "beam": "Beam Search",
    "libs": "LiBS",
    "libs_apds": "LiBS + APDS (MC Rollout)",
    "beam_apds": "Beam + APDS",
    "power_sampling": "Power Sampling (Alg. 1)",
    "power_sampling_tuned": "Power Sampling (tuned)",
    "libs_apds_tuned": "LiBS + APDS (tuned)",
    "power_beam": "Power Beam Search (APDS)",
}

# ======================================================================
# 1. Packages (installed automatically if missing)
# ======================================================================
def _can_import(name):
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False

def _pip(*pkgs):
    print("  pip install", " ".join(pkgs), flush=True)
    return subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs]).returncode == 0

def ensure(module, *pip_names):
    if _can_import(module):
        return True
    for p in pip_names:
        _pip(p)
        importlib.invalidate_caches()
        if _can_import(module):
            return True
    return False

print("=" * 80)
print("Checking packages ...")
if not _can_import("torch"):
    sys.exit("PyTorch is not installed. Install it with CUDA support first, see https://pytorch.org\n"
             "  e.g.  pip install torch --index-url https://download.pytorch.org/whl/cu121")
for mod, names in [("numpy", ["numpy"]), ("transformers", ["transformers"]), ("sentencepiece", ["sentencepiece"]),
                   ("sacrebleu", ["sacrebleu"]), ("pandas", ["pandas"]), ("matplotlib", ["matplotlib"])]:
    if not ensure(mod, *names) and mod != "sentencepiece":
        sys.exit(f"Could not install {mod}. Please run:  pip install {names[0]}")
# transformers >= 5 needs PyTorch >= 2.6. If the installed transformers cannot use the
# installed PyTorch, switch to a transformers release that supports older PyTorch.
def _transformers_sees_torch():
    code = "import transformers.utils as u, sys; sys.exit(0 if u.is_torch_available() else 1)"
    return subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
if not _transformers_sees_torch():
    import torch as _t
    print(f"  transformers cannot use the installed PyTorch {_t.__version__} -> installing a compatible transformers")
    _pip("transformers==4.46.3")
    if not _transformers_sees_torch():
        sys.exit("transformers still cannot use PyTorch. Please run:  pip install \"transformers==4.46.3\"")
    print("  compatible transformers installed - restarting the script ...", flush=True)
    os.execv(sys.executable, [sys.executable] + sys.argv)
HAVE_FASTTEXT = REPORT_ONLY or ensure("fasttext", "fasttext", "fasttext-wheel", "fasttext-numpy2-wheel")
if not HAVE_FASTTEXT:
    print("  fasttext could not be installed on this system -> using 'langid' for language ID instead.")
    if not ensure("langid", "langid"):
        sys.exit("Neither fasttext nor langid could be installed. Please run:  pip install fasttext-wheel")
print("Packages OK.")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sacrebleu

# ======================================================================
# 2. Data: FLORES-200 + language-ID model (downloaded automatically)
# ======================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
def _resolve(path):
    return path if os.path.isabs(path) else os.path.join(SCRIPT_DIR, path)
DATA_DIR = _resolve(args.data_dir)
OUT_DIR = _resolve(args.out_dir)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    try:
        print("Downloading", url, flush=True)
        urllib.request.urlretrieve(url, dest + ".part")
        os.replace(dest + ".part", dest)
        return True
    except Exception as e:
        print("  download failed:", e)
        return False

FLORES_CODE = {"hi": "hin_Deva", "en": "eng_Latn", "bn": "ben_Beng", "ta": "tam_Taml", "te": "tel_Telu"}
FT_LANG_MAP = {"hin_Deva": "hi", "eng_Latn": "en", "ben_Beng": "bn", "tam_Taml": "ta", "tel_Telu": "te"}
if SRC_LANG not in FLORES_CODE or TGT_LANG not in FLORES_CODE:
    sys.exit(f"Languages must be among {list(FLORES_CODE)}")
SRC_CODE, TGT_CODE = FLORES_CODE[SRC_LANG], FLORES_CODE[TGT_LANG]

def find_flores_dir():
    for root in [DATA_DIR, os.getcwd()]:
        for p in glob.glob(os.path.join(root, "**", f"{SRC_CODE}.devtest"), recursive=True):
            return os.path.dirname(os.path.dirname(p))
    return None

FLORES_DIR = find_flores_dir()
if FLORES_DIR is None:
    tgz = os.path.join(DATA_DIR, "flores200_dataset.tar.gz")
    if download("https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz", tgz):
        with tarfile.open(tgz) as t:
            t.extractall(DATA_DIR)
        FLORES_DIR = find_flores_dir()
if FLORES_DIR is None:
    sys.exit("Could not get FLORES-200. Download flores200_dataset.tar.gz from\n"
             "  https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz\n"
             f"and extract it into {DATA_DIR}, then run again.")

def load_flores_pair(src_code, tgt_code, split="devtest", n_samples=20):
    with open(os.path.join(FLORES_DIR, split, f"{src_code}.{split}"), encoding="utf-8") as f:
        src = [l.strip() for l in f]
    with open(os.path.join(FLORES_DIR, split, f"{tgt_code}.{split}"), encoding="utf-8") as f:
        tgt = [l.strip() for l in f]
    assert len(src) == len(tgt), "FLORES files are misaligned!"
    n = min(n_samples, len(src))
    return src[:n], tgt[:n]

sources, references = load_flores_pair(SRC_CODE, TGT_CODE, n_samples=N_SAMPLES)
print(f"FLORES-200 devtest: {len(sources)} sentence pairs ({SRC_LANG} -> {TGT_LANG})")
CKPT = os.path.abspath(args.checkpoint) if args.checkpoint else os.path.join(OUT_DIR, f"checkpoint_{SRC_LANG}-{TGT_LANG}_fast.json")

# ======================================================================
# 3. Model + language-ID (skipped with --report_only)
# ======================================================================
_original_np_array = np.array
def _patched_np_array(*a, **kw):          # NumPy 2.x / FastText compatibility
    try:
        return _original_np_array(*a, **kw)
    except (ValueError, TypeError) as e:
        if "copy" in str(e).lower():
            kw2 = dict(kw); kw2.pop("copy", None)
            return _original_np_array(*a, **kw2)
        raise
np.array = _patched_np_array

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def _norm_label(l):
    l = l.replace("__label__", "")
    return FT_LANG_MAP.get(l, l)

class _LangidLID:
    """Fallback language identifier with the same predict() interface as fasttext."""
    def __init__(self):
        from langid.langid import LanguageIdentifier, model as _m
        self.ident = LanguageIdentifier.from_modelstring(_m, norm_probs=True)
    def predict(self, text, k=1):
        ranks = self.ident.rank(text)[:k]
        return ["__label__" + l for l, _ in ranks], [float(p) for _, p in ranks]

def load_lid():
    if HAVE_FASTTEXT:
        import fasttext
        try:
            fasttext.FastText.eprint = lambda *a, **k: None
        except Exception:
            pass
        lid_path = os.path.join(DATA_DIR, "lid.176.bin")
        if not download("https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin", lid_path):
            from huggingface_hub import hf_hub_download
            shutil.copy(hf_hub_download("facebook/fasttext-language-identification", "model.bin"), lid_path)
        return fasttext.load_model(lid_path)
    return _LangidLID()

def _lid_score(text, target_ft_lang, k=5):
    labels, probs = lid.predict(text.replace("\n", " "), k=k)
    lang_probs = {_norm_label(l): float(p) for l, p in zip(labels, probs)}
    return float(lang_probs.get(target_ft_lang, 1e-8))

def classify_off_target(text, src_ft_lang, tgt_ft_lang):
    labels, _ = lid.predict(text.replace("\n", " "), k=1)
    pred = _norm_label(labels[0]) if labels else ""
    if pred == tgt_ft_lang:
        return "correct"
    elif pred == src_ft_lang:
        return "to_source"
    return "other"

def load_model():
    global tokenizer, model, DEVICE, DTYPE, AUTOCAST, lid
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    set_seed(SEED)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DTYPE = torch.float32
    AUTOCAST = bool(FAST_MODE and DEVICE == "cuda")
    if DEVICE == "cuda":
        # shared servers: use the GPU with the most free memory
        best, best_free = None, -1
        for gi in range(torch.cuda.device_count()):
            try:
                free, total = torch.cuda.mem_get_info(gi)
            except Exception as e:
                print(f"  GPU {gi}: not usable ({str(e).splitlines()[0]})")
                continue
            print(f"  GPU {gi}: {torch.cuda.get_device_name(gi)} - {free / 2**30:5.1f} GB free of {total / 2**30:5.1f} GB")
            if free > best_free:
                best, best_free = gi, free
        if best is None or best_free < 4 * 2**30:
            sys.exit("\nNo GPU has enough free memory (need about 4 GB or more). Other programs are using them.\n"
                     "Check with:  nvidia-smi   and wait until memory is free, or ask which GPU you may use,\n"
                     "then run e.g.:  CUDA_VISIBLE_DEVICES=1 python run_experiment.py")
        torch.cuda.set_device(best)
        print(f"Using GPU {best}: {torch.cuda.get_device_name(best)} ({best_free / 2**30:.1f} GB free)")
    else:
        print("!" * 80)
        print("WARNING: PyTorch cannot see a GPU - this will be VERY slow.")
        print("Check: python -c \"import torch; print(torch.cuda.is_available())\"  must print True.")
        print("If it prints False, reinstall PyTorch with CUDA from https://pytorch.org")
        print("!" * 80)
    print("Loading", MODEL_NAME, "(first run downloads ~2.5 GB) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, dtype=DTYPE)
    except TypeError:
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, torch_dtype=DTYPE)
    model = model.to(DEVICE).eval()
    lid = load_lid()
    print("Model and language-ID loaded.", flush=True)

# ==============================================================
# 4. The decoding methods (same algorithms as train.py,
#          but the Monte-Carlo rollouts run as ONE batched GPU call
#          with a KV-cache instead of thousands of one-token loops)
# ==============================================================
import math, contextlib
import torch
from transformers.modeling_outputs import BaseModelOutput

EOS_ID = None        # set in setup_methods() once the model is loaded
_DECODER = None
USE_KV_CACHE = True          # turned off automatically below if the self-test fails
MAX_ROLLOUT_BATCH = 256      # rows per GPU call (lower this if you ever get "CUDA out of memory")
LOG_1E12 = math.log(1e-12)
NONFINITE_COUNT = 0          # how often fp16 produced inf/NaN (should stay 0)

def _ac():
    """fp16 autocast on GPU in FAST_MODE (matmuls in fp16, softmax/layernorm stay fp32)."""
    return torch.autocast("cuda", dtype=torch.float16) if globals().get("AUTOCAST", False) else contextlib.nullcontext()

def _sample(probs):
    """Exact categorical sampling (inverse-CDF) - same distribution as
    torch.multinomial(probs, 1) but never crashes on tiny numerical errors."""
    c = probs.cumsum(-1)
    u = torch.rand(c.shape[0], 1, device=c.device, dtype=c.dtype) * c[:, -1:]
    return torch.searchsorted(c, u).clamp_max(c.shape[-1] - 1)

# ---------------- low-level helpers ----------------
@torch.no_grad()
def _encode_source(sentence, src_code):
    tokenizer.src_lang = src_code
    inputs = tokenizer(sentence, return_tensors="pt").to(DEVICE)
    enc = model.get_encoder()(input_ids=inputs["input_ids"],
                              attention_mask=inputs["attention_mask"], return_dict=True)
    return inputs, enc.last_hidden_state, inputs["attention_mask"]

@torch.no_grad()
def _last_logits(dec_ids, enc_h, enc_m, past=None, use_cache=False):
    """Next-token logits for every row (only the LAST position goes through
    lm_head, which saves a lot of memory with NLLB's 256k vocabulary)."""
    global NONFINITE_COUNT
    with _ac():
        out = _DECODER(input_ids=dec_ids, encoder_hidden_states=enc_h,
                       encoder_attention_mask=enc_m, past_key_values=past,
                       use_cache=use_cache, return_dict=True)
        logits = model.lm_head(out.last_hidden_state[:, -1, :])
    logits = logits.float()
    if not bool(torch.isfinite(logits).all()):
        NONFINITE_COUNT += 1
        logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
    return logits, (out.past_key_values if use_cache else None)

@torch.no_grad()
def _batched_rollouts(prefixes, enc_h, enc_m, rollout_steps, alpha):
    """Runs one ancestral-sampling rollout per row of `prefixes` [B, L]
    (all rows same length), max `rollout_steps` tokens, stopping a row at EOS.
    Returns (alpha-1) * log p(rollout)  ==  log of p^(alpha-1)(future)
    -- exactly the quantity train.py computed one rollout at a time."""
    if prefixes.shape[0] > MAX_ROLLOUT_BATCH:
        return torch.cat([_batched_rollouts(prefixes[i:i + MAX_ROLLOUT_BATCH], enc_h, enc_m, rollout_steps, alpha)
                          for i in range(0, prefixes.shape[0], MAX_ROLLOUT_BATCH)])
    B = prefixes.shape[0]
    eh = enc_h.expand(B, -1, -1)
    em = enc_m.expand(B, -1)
    logp = torch.zeros(B, dtype=torch.float64, device=prefixes.device)
    done = torch.zeros(B, dtype=torch.bool, device=prefixes.device)
    ids, step_in, past = prefixes, prefixes, None
    for _ in range(rollout_steps):
        if USE_KV_CACHE:
            logits, past = _last_logits(step_in, eh, em, past, use_cache=True)
        else:
            logits, _ = _last_logits(ids, eh, em)
        probs = torch.softmax(logits, dim=-1)
        nxt = _sample(probs)                                              # [B,1]
        p = probs.gather(1, nxt).squeeze(1).clamp_min(1e-12)
        logp = logp + torch.where(done, torch.zeros_like(logp), torch.log(p).double())
        nxt = torch.where(done.unsqueeze(1), torch.full_like(nxt, EOS_ID), nxt)
        done = done | (nxt.squeeze(1) == EOS_ID)
        if bool(done.all()):
            break
        ids = torch.cat([ids, nxt], dim=1)
        step_in = nxt
    return (alpha - 1.0) * logp

def _minmax_normalize(values):
    lo, hi = min(values), max(values)
    if abs(hi - lo) < 1e-12:
        return [1.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]

def _find_content_start(ids_row, target_id):
    pos = 0
    while pos < ids_row.shape[0] and int(ids_row[pos]) in (EOS_ID, target_id):
        pos += 1
    return max(pos, 1)

# ---------------- Method 1: Beam Search ----------------
@torch.no_grad()
def translate_beam(sentence, src_code, tgt_code, num_beams=5):
    tokenizer.src_lang = src_code
    inputs = tokenizer(sentence, return_tensors="pt").to(DEVICE)
    target_id = tokenizer.convert_tokens_to_ids(tgt_code)
    out = model.generate(**inputs, forced_bos_token_id=target_id, num_beams=num_beams, max_length=MAX_LENGTH)
    return tokenizer.batch_decode(out, skip_special_tokens=True)[0]

# ---------------- shared beam candidates for LiBS / LiBS+APDS ----------------
@torch.no_grad()
def _beam_candidates(sentence, src_code, tgt_code, num_beams, num_candidates):
    tokenizer.src_lang = src_code
    inputs = tokenizer(sentence, return_tensors="pt").to(DEVICE)
    target_id = tokenizer.convert_tokens_to_ids(tgt_code)
    out = model.generate(**inputs, forced_bos_token_id=target_id, num_beams=num_beams,
                         num_return_sequences=num_candidates, max_length=MAX_LENGTH)
    return out, tokenizer.batch_decode(out, skip_special_tokens=True)

# ---------------- Method 2: LiBS ----------------
def libs_pick(candidates, tgt_code):
    target_ft_lang = FT_LANG_MAP[tgt_code]
    scored = [(math.log(_lid_score(t, target_ft_lang, k=5) + 1e-8), t) for t in candidates]
    return sorted(scored, reverse=True)[0][1]

# ---------------- Method 3: LiBS + APDS (MC rollout) ----------------
@torch.no_grad()
def _apds_scores_all(cand_ids, enc_h, enc_m, target_id, num_rollouts, rollout_steps, alpha, top_k,
                     return_logp=False):
    """APDS score for every beam candidate (same maths as train.py's
    _apds_candidate_score), but all candidates at the same position and all
    their top-k x rollouts are sampled together in one batched call."""
    N, T = cand_ids.shape
    with _ac():
        hid = _DECODER(input_ids=cand_ids, encoder_hidden_states=enc_h.expand(N, -1, -1),
                       encoder_attention_mask=enc_m.expand(N, -1), use_cache=False,
                       return_dict=True).last_hidden_state                   # teacher-forced, causal
    starts = [_find_content_start(cand_ids[c], target_id) for c in range(N)]
    active = [True] * N
    score, count = [0.0] * N, [0] * N
    lp_sum, lp_cnt = [0.0] * N, [0] * N
    for pos in range(1, T):
        if not any(active):
            break
        with _ac():
            lg = model.lm_head(hid[:, pos - 1, :])
        probs_all = torch.softmax(torch.nan_to_num(lg.float(), nan=-1e4), dim=-1)    # p(. | ids[:, :pos])
        jobs = []
        for c in range(N):
            if not active[c] or pos < starts[c]:
                continue
            chosen = int(cand_ids[c, pos])
            lp_sum[c] += math.log(float(probs_all[c, chosen].clamp_min(1e-12)))
            lp_cnt[c] += 1
            if chosen == EOS_ID:
                active[c] = False
                continue
            probs = probs_all[c]
            k = min(top_k, probs.shape[-1])
            top_p, top_ids = torch.topk(probs, k=k)
            if not bool((top_ids == chosen).any()):
                score[c] += alpha * math.log(float(probs[chosen].clamp_min(1e-12)))
                count[c] += 1
                continue
            jobs.append((c, chosen, top_p, top_ids))
        if not jobs:
            continue
        # Beam candidates often share the same prefix. Identical prefixes have the
        # identical top-k and rollout distribution, so their rollouts are sampled
        # once and shared (each candidate's estimate keeps the same distribution).
        groups = {}
        for j, (c, _, _, tids) in enumerate(jobs):
            groups.setdefault((tuple(cand_ids[c, :pos].tolist()), tuple(tids.tolist())), []).append(j)
        keys = list(groups)
        k = jobs[0][3].shape[0]
        prefixes = torch.cat([
            torch.cat([cand_ids[jobs[groups[key][0]][0], :pos].unsqueeze(0).expand(k * num_rollouts, -1),
                       jobs[groups[key][0]][3].repeat_interleave(num_rollouts).unsqueeze(1)], dim=1)
            for key in keys])
        lv = _batched_rollouts(prefixes, enc_h, enc_m, rollout_steps, alpha).view(len(keys), k, num_rollouts)
        log_zeta_g = (torch.logsumexp(lv, dim=-1) - math.log(num_rollouts)).clamp_min(LOG_1E12)  # max(zeta,1e-12)
        job_group = {j: g for g, key in enumerate(keys) for j in groups[key]}
        for j, (c, chosen, top_p, top_ids) in enumerate(jobs):
            g = job_group[j]
            top_p, top_ids = jobs[groups[keys[g]][0]][2], jobs[groups[keys[g]][0]][3]
            logw = alpha * torch.log(top_p.double().clamp_min(1e-300)) + log_zeta_g[g]
            ci = int((top_ids == chosen).nonzero(as_tuple=False)[0].item())
            score[c] += max(float(logw[ci]), LOG_1E12) - max(float(torch.logsumexp(logw, 0)), LOG_1E12)
            count[c] += 1
    apds = [score[c] / max(count[c], 1) for c in range(N)]
    if return_logp:
        return apds, [lp_sum[c] / max(lp_cnt[c], 1) for c in range(N)]
    return apds

@torch.no_grad()
def libs_apds_pick(sentence, src_code, tgt_code, cand_ids, candidates,
                   num_rollouts, rollout_steps, alpha, apds_top_k, lid_weight, apds_weight):
    _, enc_h, enc_m = _encode_source(sentence, src_code)
    target_id = tokenizer.convert_tokens_to_ids(tgt_code)
    target_ft_lang = FT_LANG_MAP[tgt_code]
    lid_scores = [_lid_score(t, target_ft_lang, k=5) for t in candidates]
    apds_scores = _apds_scores_all(cand_ids, enc_h, enc_m, target_id,
                                   num_rollouts, rollout_steps, alpha, apds_top_k)
    nl, na = _minmax_normalize(lid_scores), _minmax_normalize(apds_scores)
    combined = [lid_weight * l + apds_weight * a for l, a in zip(nl, na)]
    return candidates[max(range(len(candidates)), key=lambda i: combined[i])]

# ---------------- Method 4: Beam + APDS ----------------
@torch.no_grad()
def translate_beam_apds(sentence, src_code, tgt_code, num_beams=10, num_candidates=10,
                        num_rollouts=3, alpha=2.0):
    tokenizer.src_lang = src_code
    inputs = tokenizer(sentence, return_tensors="pt").to(DEVICE)
    target_id = tokenizer.convert_tokens_to_ids(tgt_code)
    out = model.generate(**inputs, forced_bos_token_id=target_id, num_beams=num_beams,
                         num_return_sequences=num_candidates, max_length=MAX_LENGTH, early_stopping=True,
                         return_dict_in_generate=True, output_scores=True)
    candidates = tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
    scores = (out.sequences_scores.detach().cpu().tolist()
              if getattr(out, "sequences_scores", None) is not None else [0.0] * len(candidates))
    if not candidates:
        return ""
    s = torch.tensor(scores, dtype=torch.float32)
    probabilities = torch.softmax(alpha * (s - s.max()), dim=0)
    counts = torch.zeros(len(candidates))
    for _ in range(num_rollouts):
        counts[torch.multinomial(probabilities, 1).item()] += 1
    return candidates[torch.argmax(counts).item()]

# ---------------- Method 5: Power Sampling (Algorithm 1, jackknife) ----------------
def _jackknife_power_scores(log_p, lv, alpha):
    """Same formula as train.py's _jackknife_power_scores, computed in log
    space so tiny probabilities can never underflow to 0 (which crashed
    torch.multinomial in the original on rare long sentences)."""
    K, M = lv.shape
    log_pow = alpha * log_p
    p_hat = torch.softmax(log_pow + torch.logsumexp(lv, 1) - math.log(M), 0)
    if M < 2:
        return p_hat
    eye = torch.eye(M, dtype=torch.bool, device=lv.device)
    lv_loo = lv.unsqueeze(1).expand(K, M, M).masked_fill(eye.unsqueeze(0), float("-inf"))
    log_zeta_loo = torch.logsumexp(lv_loo, dim=2) - math.log(M - 1)          # [K, M]
    loo_sum = torch.softmax(log_pow.unsqueeze(1) + log_zeta_loo, dim=0).sum(1)
    p_jk = (M * p_hat - ((M - 1) / M) * loo_sum).clamp_min(0.0)
    total = p_jk.sum()
    out = p_hat if (not torch.isfinite(total)) or total <= 0 else p_jk / total
    if (not torch.isfinite(out).all()) or out.sum() <= 0:
        out = torch.softmax(log_pow, 0)
    return out

@torch.no_grad()
def translate_power_sampling(sentence, src_code, tgt_code, alpha=4.0, top_k=8,
                             num_rollouts=8, rollout_steps=16, max_length=MAX_LENGTH):
    _, enc_h, enc_m = _encode_source(sentence, src_code)
    target_id = tokenizer.convert_tokens_to_ids(tgt_code)
    ids = torch.tensor([[EOS_ID, target_id]], device=DEVICE)
    for _ in range(max_length):
        logits, _ = _last_logits(ids, enc_h, enc_m)
        probs = torch.softmax(logits, dim=-1)[0]
        k = min(top_k, probs.shape[-1])
        top_p, top_ids = torch.topk(probs, k=k)
        prefixes = torch.cat([ids.expand(k * num_rollouts, -1),
                              top_ids.repeat_interleave(num_rollouts).unsqueeze(1)], dim=1)
        lv = _batched_rollouts(prefixes, enc_h, enc_m, rollout_steps, alpha).view(k, num_rollouts)
        jk = _jackknife_power_scores(torch.log(top_p.double().clamp_min(1e-300)), lv, alpha)
        chosen = top_ids[torch.multinomial(jk.float(), 1).item()].view(1, 1)
        ids = torch.cat([ids, chosen], dim=1)
        if chosen.item() == EOS_ID:
            break
    else:
        logits, _ = _last_logits(ids, enc_h, enc_m)
        last = torch.multinomial(torch.softmax(logits * alpha, dim=-1)[0], 1).view(1, 1)
        ids = torch.cat([ids, last], dim=1)
    return tokenizer.decode(ids[0], skip_special_tokens=True)

# ---------------- Method 6: Power Sampling, tuned for translation ----------------
def _banned_next_tokens(seq, n):
    """Tokens that would repeat an n-gram already present in `seq` (no-repeat-ngram rule)."""
    if n <= 0 or len(seq) < n:
        return set()
    prefix = tuple(seq[-(n - 1):]) if n > 1 else tuple()
    return {seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix}

@torch.no_grad()
def translate_power_sampling_tuned(sentence, src_code, tgt_code, alpha=8.0, top_k=8, num_rollouts=8,
                                   rollout_steps=24, no_repeat_ngram=3, len_ratio=2.0, len_extra=10,
                                   greedy=True):
    """Same future-aware scoring as Algorithm 1 (top-K shortlist, M Monte-Carlo rollouts,
    jackknife-corrected power distribution), with four changes for translation:
      1. tokens that would repeat a 3-gram are removed from the shortlist,
      2. output length is capped relative to the source length,
      3. the next token is the arg-max of the corrected power distribution (no random draw),
      4. sharper exponent (alpha=8) and longer rollouts (24 steps)."""
    inputs, enc_h, enc_m = _encode_source(sentence, src_code)
    target_id = tokenizer.convert_tokens_to_ids(tgt_code)
    max_len = min(MAX_LENGTH, int(len_ratio * inputs["input_ids"].shape[1]) + len_extra)
    ids = torch.tensor([[EOS_ID, target_id]], device=DEVICE)
    out_tokens = []
    for _ in range(max_len):
        logits, _ = _last_logits(ids, enc_h, enc_m)
        banned = _banned_next_tokens(out_tokens, no_repeat_ngram)
        if banned:
            logits[0, list(banned)] = float("-inf")
        probs = torch.softmax(logits, dim=-1)[0]
        k = min(top_k, int((probs > 0).sum()))
        top_p, top_ids = torch.topk(probs, k=k)
        prefixes = torch.cat([ids.expand(k * num_rollouts, -1),
                              top_ids.repeat_interleave(num_rollouts).unsqueeze(1)], dim=1)
        lv = _batched_rollouts(prefixes, enc_h, enc_m, rollout_steps, alpha).view(k, num_rollouts)
        jk = _jackknife_power_scores(torch.log(top_p.double().clamp_min(1e-300)), lv, alpha)
        idx = int(torch.argmax(jk).item()) if greedy else torch.multinomial(jk.float(), 1).item()
        chosen = top_ids[idx].view(1, 1)
        ids = torch.cat([ids, chosen], dim=1)
        if chosen.item() == EOS_ID:
            break
        out_tokens.append(int(chosen.item()))
    return tokenizer.decode(ids[0], skip_special_tokens=True)

# ---------------- Method 7: LiBS + APDS, tuned ----------------
@torch.no_grad()
def libs_apds_tuned_pick(sentence, src_code, tgt_code, cand_ids, candidates,
                         num_rollouts, rollout_steps, alpha, apds_top_k, w_model, w_apds, w_lid):
    """Scores every beam candidate in log space, as in the LiBS formula:
         w_model * avg log p(candidate) + w_apds * APDS look-ahead score + w_lid * log P_LiD(target)
    No min-max normalisation, so when all candidates are already in the right language
    (P_LiD ~ 0.99) the language term stays tiny instead of being blown up to a 0-1 range."""
    _, enc_h, enc_m = _encode_source(sentence, src_code)
    target_id = tokenizer.convert_tokens_to_ids(tgt_code)
    target_ft_lang = FT_LANG_MAP[tgt_code]
    apds, logp = _apds_scores_all(cand_ids, enc_h, enc_m, target_id, num_rollouts, rollout_steps,
                                  alpha, apds_top_k, return_logp=True)
    lid = [math.log(_lid_score(t, target_ft_lang, k=5) + 1e-8) for t in candidates]
    combined = [w_model * logp[i] + w_apds * apds[i] + w_lid * lid[i] for i in range(len(candidates))]
    return candidates[max(range(len(candidates)), key=lambda i: combined[i])]

# ---------------- Method 8: Power Beam Search ----------------
@torch.no_grad()
def translate_power_beam(sentence, src_code, tgt_code, beam_size=4, alpha=4.0, top_k=4, num_rollouts=4,
                         rollout_steps=16, no_repeat_ngram=3, len_ratio=2.0, len_extra=10):
    """Beam search over the jackknife-corrected power distribution. At every step each live
    hypothesis shortlists its top-K next tokens, scores them with Monte-Carlo rollouts
    (p^alpha * zeta, jackknife corrected), and the cumulative log of these corrected
    probabilities ranks the hypotheses. Keeps `beam_size` alternatives alive, so one weak
    choice can be recovered from - unlike token-by-token sampling."""
    inputs, enc_h, enc_m = _encode_source(sentence, src_code)
    target_id = tokenizer.convert_tokens_to_ids(tgt_code)
    max_len = min(MAX_LENGTH, int(len_ratio * inputs["input_ids"].shape[1]) + len_extra)
    alive = [([EOS_ID, target_id], 0.0)]          # (token list, cumulative log power-prob)
    finished = []
    for step in range(max_len):
        if not alive:
            break
        ids = torch.tensor([a[0] for a in alive], device=DEVICE)
        A = ids.shape[0]
        logits, _ = _last_logits(ids, enc_h.expand(A, -1, -1), enc_m.expand(A, -1))
        for a, (toks, _) in enumerate(alive):
            banned = _banned_next_tokens(toks[2:], no_repeat_ngram)
            if banned:
                logits[a, list(banned)] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        k = min(top_k, int((probs > 0).sum(-1).min()))
        top_p, top_ids = torch.topk(probs, k=k, dim=-1)                       # [A, k]
        prefixes = torch.cat([ids.repeat_interleave(k * num_rollouts, dim=0),
                              top_ids.reshape(-1).repeat_interleave(num_rollouts).unsqueeze(1)], dim=1)
        lv = _batched_rollouts(prefixes, enc_h, enc_m, rollout_steps, alpha).view(A, k, num_rollouts)
        cands = []
        for a, (toks, sc) in enumerate(alive):
            jk = _jackknife_power_scores(torch.log(top_p[a].double().clamp_min(1e-300)), lv[a], alpha)
            for j in range(k):
                cands.append((toks + [int(top_ids[a, j])], sc + math.log(max(float(jk[j]), 1e-12))))
        cands.sort(key=lambda c: c[1], reverse=True)
        alive = []
        for toks, sc in cands:
            if toks[-1] == EOS_ID:
                finished.append((toks, sc / (len(toks) - 2)))                  # length-normalised
            else:
                alive.append((toks, sc))
            if len(alive) == beam_size:
                break
        if len(finished) >= beam_size:
            break
    if not finished:
        finished = [(toks, sc / max(len(toks) - 2, 1)) for toks, sc in alive]
    best = max(finished, key=lambda f: f[1])[0]
    return tokenizer.decode(torch.tensor(best), skip_special_tokens=True)

# ---------------- self-test: is the fast KV-cache path exact? ----------------
@torch.no_grad()
def _self_test():
    global USE_KV_CACHE, AUTOCAST
    saved_ac = globals().get("AUTOCAST", False)
    AUTOCAST = False
    try:
        _, eh, em = _encode_source("नमस्ते, आप कैसे हैं?", SRC_CODE)
        tid = tokenizer.convert_tokens_to_ids(TGT_CODE)
        ids = torch.tensor([[EOS_ID, tid, 17, 42, 99]], device=DEVICE)
        ref = model(encoder_outputs=BaseModelOutput(last_hidden_state=eh), attention_mask=em,
                    decoder_input_ids=ids).logits[:, -1, :].float()
        full, _ = _last_logits(ids, eh, em)
        _, past = _last_logits(ids[:, :3], eh, em, use_cache=True)
        _, past = _last_logits(ids[:, 3:4], eh, em, past, use_cache=True)
        inc, _ = _last_logits(ids[:, 4:5], eh, em, past, use_cache=True)
        tol = 1e-3
        assert (full - ref).abs().max() < tol, "decoder/lm_head mismatch"
        USE_KV_CACHE = bool((inc - ref).abs().max() < tol)
    except AssertionError:
        raise
    except Exception as e:
        print("KV-cache not usable with this transformers version (", e, ")")
        USE_KV_CACHE = False
    AUTOCAST = saved_ac
    if AUTOCAST:
        a, _ = _last_logits(ids, eh, em)
        ok = bool(torch.isfinite(a).all()) and int(a.argmax()) == int(full.argmax())
        if not ok:
            AUTOCAST = False
            print("fp16 check failed -> using fp32 (slower but safe)")
    print("Fast mode (fp16):", "ON" if AUTOCAST else "OFF")
    print("Self-test passed. Fast KV-cache rollouts:", "ON" if USE_KV_CACHE else "OFF (slower but still correct)")

def setup_methods():
    global EOS_ID, _DECODER
    EOS_ID = tokenizer.eos_token_id
    _DECODER = model.get_decoder()
    _self_test()

# ======================================================================
# 5. Translate (resumable, Ctrl+C safe)
# ======================================================================
records = {}

def _find_checkpoints():
    """Every progress file for this language pair in the likely places (also Colab downloads
    renamed by the browser, e.g. 'checkpoint_hi-en_fast (1).json')."""
    pat = f"checkpoint_{SRC_LANG}-{TGT_LANG}*.json"
    dirs = [OUT_DIR, SCRIPT_DIR, os.path.join(SCRIPT_DIR, "LiBS_results"),
            os.getcwd(), os.path.join(os.getcwd(), "LiBS_results"),
            os.path.join(os.path.expanduser("~"), "Downloads")]
    found = [CKPT] if os.path.exists(CKPT) else []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, pat))):
            f = os.path.abspath(f)
            if f not in found and not f.endswith(".tmp"):
                found.append(f)
    return found

def load_ckpt():
    files = _find_checkpoints()
    if not files:
        print("No saved progress found - starting fresh.")
        print(f"  (to reuse Colab progress, put checkpoint_{SRC_LANG}-{TGT_LANG}_fast.json into {OUT_DIR})")
        return
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as e:
            print(f"  could not read {f}: {e}")
            continue
        added = 0
        for r in data:
            cur = records.get(r["src"])
            if cur is None:
                records[r["src"]] = r
                added += len(r.get("hyps", {}))
            else:                                   # merge: keep every method result we have
                for m, h in r.get("hyps", {}).items():
                    if m not in cur["hyps"]:
                        cur["hyps"][m] = h
                        cur["labels"][m] = r["labels"].get(m, "")
                        cur["secs"][m] = r["secs"].get(m, 0.0)
                        added += 1
        print(f"Loaded progress file: {f}  ({len(data)} sentences, {added} method results)")
    print(f"Progress will be saved to: {CKPT}")

def save_ckpt():
    tmp = CKPT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(list(records.values()), f, ensure_ascii=False)
    os.replace(tmp, CKPT)

def run_one(i, sent, rec):
    src_ft, tgt_ft = FT_LANG_MAP[SRC_CODE], FT_LANG_MAP[TGT_CODE]
    cache = {}
    def candidates():
        if "c" not in cache:
            t = time.time()
            cache["c"] = _beam_candidates(sent, SRC_CODE, TGT_CODE, NUM_BEAMS, NUM_CANDIDATES)
            cache["t"] = time.time() - t
        return cache["c"], cache["t"]

    for m in METHOD_NAMES:
        if m in rec["hyps"]:
            continue
        set_seed(SEED + 1000 * i + ALL_METHODS.index(m))
        extra = 0.0
        t = time.time()
        if m == "beam":
            h = translate_beam(sent, SRC_CODE, TGT_CODE, num_beams=NUM_BEAMS)
        elif m == "libs":
            (ci, cs), extra = candidates(); t = time.time()
            h = libs_pick(cs, TGT_CODE)
        elif m == "libs_apds":
            (ci, cs), extra = candidates(); t = time.time()
            h = libs_apds_pick(sent, SRC_CODE, TGT_CODE, ci, cs, MC_NUM_ROLLOUTS, MC_ROLLOUT_STEPS,
                               MC_POWER_ALPHA, APDS_TOP_K, LID_WEIGHT, APDS_WEIGHT)
        elif m == "beam_apds":
            h = translate_beam_apds(sent, SRC_CODE, TGT_CODE, num_beams=NUM_BEAMS, num_candidates=NUM_CANDIDATES,
                                    num_rollouts=MC_NUM_ROLLOUTS, alpha=MC_POWER_ALPHA)
        elif m == "power_sampling":
            h = translate_power_sampling(sent, SRC_CODE, TGT_CODE, alpha=POWER_ALPHA, top_k=POWER_TOP_K,
                                         num_rollouts=POWER_NUM_ROLLOUTS, rollout_steps=POWER_ROLLOUT_STEPS)
        elif m == "power_sampling_tuned":
            h = translate_power_sampling_tuned(sent, SRC_CODE, TGT_CODE, alpha=TUNED_ALPHA, top_k=TUNED_TOP_K,
                                               num_rollouts=TUNED_NUM_ROLLOUTS, rollout_steps=TUNED_ROLLOUT_STEPS,
                                               no_repeat_ngram=TUNED_NO_REPEAT_NGRAM, greedy=TUNED_GREEDY)
        elif m == "libs_apds_tuned":
            (ci, cs), extra = candidates(); t = time.time()
            h = libs_apds_tuned_pick(sent, SRC_CODE, TGT_CODE, ci, cs, MC_NUM_ROLLOUTS, MC_ROLLOUT_STEPS,
                                     MC_POWER_ALPHA, APDS_TOP_K, LA_W_MODEL, LA_W_APDS, LA_W_LID)
        elif m == "power_beam":
            h = translate_power_beam(sent, SRC_CODE, TGT_CODE, beam_size=PB_BEAM, alpha=PB_ALPHA, top_k=PB_TOP_K,
                                     num_rollouts=PB_NUM_ROLLOUTS, rollout_steps=PB_ROLLOUT_STEPS)
        rec["hyps"][m] = h
        rec["labels"][m] = classify_off_target(h, src_ft, tgt_ft)
        rec["secs"][m] = time.time() - t + extra

_OOM_ERROR = getattr(torch.cuda, "OutOfMemoryError", MemoryError)

def run_all():
    global MAX_ROLLOUT_BATCH
    todo = [(i, s) for i, s in enumerate(sources)
            if s not in records or any(m not in records[s]["hyps"] for m in METHOD_NAMES)]
    print("=" * 80)
    print(f"Saved results found for the {len(sources)} sentences of this run:")
    for m in METHOD_NAMES:
        done_m = sum(1 for s in sources if s in records and m in records[s]["hyps"])
        print(f"  {METHOD_LABELS[m]:<28} {done_m:5d} / {len(sources)} done")
    full = len(sources) - len(todo)
    partial = sum(1 for _, s in todo if s in records and records[s]["hyps"])
    print(f"\nFully complete sentences: {full} / {len(sources)}")
    print(f"Sentences with SOME methods saved: {partial}  -> only their missing methods will run (saved ones are reused)")
    print(f"Sentences not started yet: {len(todo) - partial}")
    print("Methods:", ", ".join(METHOD_LABELS[m] for m in METHOD_NAMES))
    print("Press Ctrl+C at any time to stop and write the results for the finished sentences.")
    print("=" * 80, flush=True)
    start = time.time()
    try:
        for n_done, (i, sent) in enumerate(todo, 1):
            t0 = time.time()
            rec = records.get(sent) or {"idx": i, "src": sent, "ref": references[i], "hyps": {}, "labels": {}, "secs": {}}
            missing = [m for m in METHOD_NAMES if m not in rec["hyps"]]
            while True:
                try:
                    run_one(i, sent, rec)
                    break
                except _OOM_ERROR:
                    torch.cuda.empty_cache()
                    if MAX_ROLLOUT_BATCH <= 8:
                        raise
                    MAX_ROLLOUT_BATCH = max(8, MAX_ROLLOUT_BATCH // 2)
                    print(f"  GPU memory full - retrying sentence {i+1} with smaller batches ({MAX_ROLLOUT_BATCH})")
            records[sent] = rec
            save_ckpt()
            avg = (time.time() - start) / n_done
            left = avg * (len(todo) - n_done)
            eta = (datetime.datetime.now() + datetime.timedelta(seconds=left)).strftime("%d %b %H:%M")
            ran = "all methods" if len(missing) == len(METHOD_NAMES) else "ran only: " + ", ".join(missing)
            print(f"  [{i+1}/{len(sources)}] {time.time() - t0:6.1f}s | avg {avg:6.1f}s/sent | "
                  f"left {left/3600:5.2f} h | finishes ~{eta} | {ran}", flush=True)
        print(f"\nAll {len(sources)} sentences done.")
    except KeyboardInterrupt:
        save_ckpt()
        print("\n\nStopped by Ctrl+C - progress saved. Building results for the finished sentences ...")
    if NONFINITE_COUNT:
        print(f"Note: fp16 produced {NONFINITE_COUNT} non-finite values (handled). "
              f"If this number is large, run again with --no_fast.")

# ======================================================================
# 6. Results: tables, charts, significance, examples
# ======================================================================
def report():
    # ==============================================================
    # STEP 7 - Results: BLEU, chrF++, TER, off-target rate, speed
    #          + tables (CSV) and charts (PNG) for the presentation
    # ==============================================================
    import sacrebleu
    import pandas as pd
    import matplotlib.pyplot as plt

    rows_in_order = sorted([records[s] for s in sources
                            if s in records and all(m in records[s]["hyps"] for m in METHOD_NAMES)],
                           key=lambda r: r["idx"])
    if not rows_in_order:
        have = {m: sum(1 for r in records.values() if m in r["hyps"]) for m in ALL_METHODS}
        print("No sentence has results for ALL selected methods yet. Sentences per method:", have)
        print("Use --methods to choose methods that exist, e.g. --methods beam,libs,libs_apds")
        return
    refs = [r["ref"] for r in rows_in_order]
    hyps = {m: [r["hyps"][m] for r in rows_in_order] for m in METHOD_NAMES}
    labs = {m: [r["labels"][m] for r in rows_in_order] for m in METHOD_NAMES}
    n = len(rows_in_order)

    table = []
    for m in METHOD_NAMES:
        table.append({
            "Method": METHOD_LABELS[m],
            "BLEU": sacrebleu.corpus_bleu(hyps[m], [refs]).score,
            "chrF++": sacrebleu.corpus_chrf(hyps[m], [refs], word_order=2).score,
            "TER": sacrebleu.corpus_ter(hyps[m], [refs]).score,
            "Correct %": 100 * labs[m].count("correct") / n,
            "To-Source %": 100 * labs[m].count("to_source") / n,
            "Other %": 100 * labs[m].count("other") / n,
            "Avg sec/sent": sum(r["secs"][m] for r in rows_in_order) / n,
        })
    df = pd.DataFrame(table).set_index("Method")
    base = df.loc[METHOD_LABELS["beam"], "BLEU"]
    df["Δ BLEU vs Beam"] = df["BLEU"] - base

    pd.set_option("display.width", 200)
    print(f"RESULTS: {SRC_LANG.upper()} -> {TGT_LANG.upper()}  |  FLORES-200 devtest, {n} sentences  |  {MODEL_NAME}")
    print("(BLEU / chrF++ / Correct%: higher is better.  TER / To-Source%: lower is better.)\n")
    print(df.round(2).to_string())
    best = df["BLEU"].idxmax()
    print(f"\nBest BLEU: {best} ({df.loc[best, 'BLEU']:.2f})")

    # ---------- save files ----------
    csv_path = os.path.join(OUT_DIR, f"results_table_{SRC_LANG}-{TGT_LANG}_{n}sent.csv")
    df.round(4).to_csv(csv_path)
    txt_path = os.path.join(OUT_DIR, f"results_{SRC_LANG}-{TGT_LANG}_{n}sent.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Progress: {n}/{len(sources)} sentences\n\n")
        for j, r in enumerate(rows_in_order):
            f.write(f"[{j+1}] SRC: {r['src']}\n    REF: {r['ref']}\n")
            for m in METHOD_NAMES:
                f.write(f"    {METHOD_LABELS[m]}: {r['hyps'][m]}  ({r['labels'][m]})\n")
            f.write("\n")
        f.write("\n" + df.round(2).to_string() + "\n")

    # ---------- charts ----------
    labels_short = [METHOD_LABELS[m] for m in METHOD_NAMES]
    colors = ["#7f8c8d", "#2e86de", "#10ac84", "#f39c12", "#8e44ad", "#c0392b", "#16a085", "#d35400"][:len(METHOD_NAMES)]

    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    for ax, col, title in [(axes[0], "BLEU", "BLEU (higher = better)"),
                           (axes[1], "chrF++", "chrF++ (higher = better)"),
                           (axes[2], "TER", "TER (lower = better)")]:
        vals = df[col].values
        bars = ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels_short, rotation=25, ha="right")
        ax.set_title(title); ax.bar_label(bars, fmt="%.2f")
        ax.set_ylim(0, max(max(vals) * 1.15, 1))
    fig.suptitle(f"{SRC_LANG.upper()}→{TGT_LANG.upper()} translation quality, FLORES-200 ({n} sentences)")
    plt.tight_layout()
    q_path = os.path.join(OUT_DIR, f"chart_quality_{SRC_LANG}-{TGT_LANG}_{n}sent.png")
    plt.savefig(q_path, dpi=150, bbox_inches="tight"); plt.close('all')

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    x = range(len(METHOD_NAMES))
    axes[0].bar(x, df["Correct %"], color="#10ac84", label="Correct language")
    axes[0].bar(x, df["To-Source %"], bottom=df["Correct %"], color="#ee5253", label="Copied source language")
    axes[0].bar(x, df["Other %"], bottom=df["Correct %"] + df["To-Source %"], color="#c8d6e5", label="Other language")
    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(labels_short, rotation=25, ha="right")
    axes[0].set_ylabel("% of sentences"); axes[0].set_title("Off-target analysis"); axes[0].legend(loc="lower right")
    bars = axes[1].bar(x, df["Avg sec/sent"], color=colors)
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(labels_short, rotation=25, ha="right")
    axes[1].bar_label(bars, fmt="%.2fs"); axes[1].set_title("Decoding cost (seconds per sentence, GPU)")
    plt.tight_layout()
    o_path = os.path.join(OUT_DIR, f"chart_offtarget_speed_{SRC_LANG}-{TGT_LANG}_{n}sent.png")
    plt.savefig(o_path, dpi=150, bbox_inches="tight"); plt.close('all')

    print("\nSaved:\n ", csv_path, "\n ", txt_path, "\n ", q_path, "\n ", o_path)

    # ---------- does the result change as we add more sentences? ----------
    steps = sorted({k for k in [10, 20, 50, 100, 200, 300, 500, 750, 1000] if k < n} | {n})
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for m, col in zip(METHOD_NAMES, colors):
        b = [sacrebleu.corpus_bleu(hyps[m][:k], [refs[:k]]).score for k in steps]
        c = [sacrebleu.corpus_chrf(hyps[m][:k], [refs[:k]], word_order=2).score for k in steps]
        axes[0].plot(steps, b, "o-", color=col, label=METHOD_LABELS[m])
        axes[1].plot(steps, c, "o-", color=col, label=METHOD_LABELS[m])
    for ax, t in [(axes[0], "BLEU"), (axes[1], "chrF++")]:
        ax.set_xlabel("number of sentences evaluated"); ax.set_ylabel(t)
        ax.set_title(f"{t} as more sentences are added"); ax.grid(alpha=.3)
    axes[0].legend()
    plt.tight_layout()
    c_path = os.path.join(OUT_DIR, f"chart_convergence_{SRC_LANG}-{TGT_LANG}_{n}sent.png")
    plt.savefig(c_path, dpi=150, bbox_inches="tight"); plt.close('all')
    print("Saved:", c_path)

    # ==============================================================
    # STEP 8 - WHICH METHOD IS REALLY BETTER?  (statistical significance)
    #   Paired bootstrap: resample the sentences 1000 times and check how
    #   often method A beats method B. If the 95% range of (A - B) includes
    #   0, the difference is NOT significant (could be luck).
    # ==============================================================
    import itertools
    import numpy as np
    from sacrebleu.metrics import BLEU, CHRF

    B_RESAMPLES = 1000
    rng = np.random.default_rng(0)
    N = len(refs)
    samples = rng.integers(0, N, size=(B_RESAMPLES, N))

    def bootstrap(metric_obj, m):
        try:   # fast path: per-sentence statistics, summed per resample (same maths as sacrebleu)
            st = np.array(metric_obj._extract_corpus_statistics(hyps[m], [refs]), dtype=np.float64)
            return np.array([metric_obj._compute_score_from_stats(st[s].sum(0).tolist()).score for s in samples])
        except Exception:
            return np.array([metric_obj.corpus_score([hyps[m][i] for i in s], [[refs[i] for i in s]]).score
                             for s in samples])

    sig_rows = []
    for metric_name, metric_obj in [("BLEU", BLEU()), ("chrF++", CHRF(word_order=2))]:
        boot = {m: bootstrap(metric_obj, m) for m in METHOD_NAMES}
        print("=" * 100)
        print(f"{metric_name}: PAIRWISE SIGNIFICANCE ({B_RESAMPLES} resamples, {N} sentences)")
        print("=" * 100)
        rows = []
        for a, b in itertools.combinations(METHOD_NAMES, 2):
            d = boot[a] - boot[b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            sig = (lo > 0) or (hi < 0)
            better = (METHOD_LABELS[a] if d.mean() > 0 else METHOD_LABELS[b]) if sig else "tie"
            rows.append({"A": METHOD_LABELS[a], "B": METHOD_LABELS[b], "A − B": round(d.mean(), 2),
                         "95% range": f"[{lo:.2f}, {hi:.2f}]", "A better in": f"{100 * (d > 0).mean():.0f}%",
                         "Significant?": "YES" if sig else "no", "Winner": better})
            sig_rows.append({"Metric": metric_name, **rows[-1]})
        print(pd.DataFrame(rows).to_string(index=False))

        mean = {m: boot[m].mean() for m in METHOD_NAMES}
        best = max(mean, key=mean.get)
        print(f"\nRANKING by {metric_name}:")
        for r, m in enumerate(sorted(METHOD_NAMES, key=mean.get, reverse=True), 1):
            if m == best:
                tag = "<- best"
            else:
                lo = np.percentile(boot[best] - boot[m], 2.5)
                tag = "statistically TIED with best" if lo <= 0 else "significantly WORSE than best"
            print(f"  {r}. {METHOD_LABELS[m]:<28}{mean[m]:7.2f}   {tag}")
        print()

    pd.DataFrame(sig_rows).to_csv(os.path.join(OUT_DIR, f"significance_{SRC_LANG}-{TGT_LANG}_{N}sent.csv"), index=False)

    # ---------- sentence-by-sentence head-to-head vs Beam Search ----------
    if "beam" in METHOD_NAMES:
        print("=" * 100)
        print("HEAD-TO-HEAD vs BEAM SEARCH (sentence-level chrF++, ±0.5 counts as same)")
        print("=" * 100)
        sent_chrf = {m: [sacrebleu.sentence_chrf(hyps[m][i], [refs[i]], word_order=2).score for i in range(N)]
                     for m in METHOD_NAMES}
        for m in METHOD_NAMES:
            if m == "beam":
                continue
            better = sum(sent_chrf[m][i] > sent_chrf["beam"][i] + 0.5 for i in range(N))
            worse = sum(sent_chrf[m][i] < sent_chrf["beam"][i] - 0.5 for i in range(N))
            print(f"  {METHOD_LABELS[m]:<28} better on {better:4d} | same on {N - better - worse:4d} | "
                  f"worse on {worse:4d}   (of {N})")

    # ==============================================================
    # STEP 9 - Example translations to show in the presentation
    # ==============================================================
    SHOW = 5
    for r in rows_in_order[:SHOW]:
        print(f"[{r['idx']+1}] SRC: {r['src']}")
        print(f"     REF: {r['ref']}")
        for m in METHOD_NAMES:
            s = sacrebleu.sentence_bleu(r["hyps"][m], [r["ref"]]).score
            print(f"     {METHOD_LABELS[m]:<26} (BLEU {s:5.1f}, {r['labels'][m]}): {r['hyps'][m]}")
        print()


# ======================================================================
# 7. Main
# ======================================================================
if __name__ == "__main__":
    load_ckpt()
    if not REPORT_ONLY:
        load_model()
        setup_methods()
        run_all()
    else:
        print("--report_only: skipping translation.")
    print("\n" + "=" * 80)
    report()
    print("\nAll results are in:", OUT_DIR)
