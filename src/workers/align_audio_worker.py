#!/usr/bin/env python3
"""
CPU-Only Database Audio Forced-Alignment & Beat Slicer
Aligns an existing post/feed TTS audio file (ttsAudioUrl) to storyboard beats using
local Wav2Vec2ForCTC + torchaudio.functional.forced_align on CPU (0W GPU load).
Automatically absorbs and trims trailing markdown link titles spoken at the end.
"""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

torch.set_num_threads(4)

ONES = [
    "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE",
    "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN",
    "SEVENTEEN", "EIGHTEEN", "NINETEEN",
]
TENS = ["", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY"]


def int_to_words(n: int) -> str:
    if n < 0:
        return "MINUS " + int_to_words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        rem = n % 10
        return TENS[n // 10] + (" " + ONES[rem] if rem else "")
    if n < 1000:
        rem = n % 100
        return ONES[n // 100] + " HUNDRED" + (" " + int_to_words(rem) if rem else "")
    if n < 1_000_000:
        rem = n % 1000
        return int_to_words(n // 1000) + " THOUSAND" + (" " + int_to_words(rem) if rem else "")
    return " ".join(ONES[int(d)] for d in str(n))


def expand_numbers(text: str) -> str:
    def repl(m: re.Match) -> str:
        raw = m.group(0)
        suffix = ""
        if raw.lower().endswith("k") and raw[:-1].isdigit():
            return int_to_words(int(raw[:-1])) + " THOUSAND"
        if raw.lower().endswith("m") and raw[:-1].isdigit():
            return int_to_words(int(raw[:-1])) + " MILLION"
        num_str = re.sub(r"[^0-9]", "", raw)
        if not num_str:
            return raw
        val = int(num_str)
        if 1900 <= val <= 2099:
            hi, lo = val // 100, val % 100
            if lo == 0:
                return int_to_words(val)
            return int_to_words(hi) + (" OH " + ONES[lo] if lo < 10 else " " + int_to_words(lo))
        return int_to_words(val) + suffix

    return re.sub(r"\b\d+[kKmM]?\b", repl, text)


def to_speakable_web_route(raw: str) -> str:
    """Matches apps/web/app/api/feed/[id]/tts/route.ts toSpeakableText()."""
    s = raw or ""
    s = re.sub(r"<[^>]*>?", " ", s)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"&amp;", "&", s, flags=re.I)
    s = re.sub(r"&quot;", '"', s, flags=re.I)
    s = re.sub(r"&#39;|&apos;", "'", s, flags=re.I)
    s = re.sub(r"&lt;", "<", s, flags=re.I)
    s = re.sub(r"&gt;", ">", s, flags=re.I)
    s = re.sub(r"&nbsp;", " ", s, flags=re.I)
    s = re.sub(r"[*_`#>~]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_words(text: str):
    """Returns list of (display_word, ctc_clean_word) pairs."""
    expanded = expand_numbers(text.replace("’", "'").replace("—", " ").replace("–", " ").replace("-", " "))
    raw_tokens = expanded.split()
    pairs = []
    for tok in raw_tokens:
        clean = re.sub(r"[^A-Z']", "", tok.upper()).strip("'")
        if clean:
            pairs.append((tok, clean))
    return pairs


def extract_chunked_log_probs(model, processor, wav_16k: np.ndarray, sr: int = 16000) -> torch.Tensor:
    """Runs Wav2Vec2ForCTC in overlapping 28s windows on CPU so memory stays tiny."""
    total_samples = len(wav_16k)
    win_sec = 28.0
    ctx_sec = 2.0
    win_samples = int(win_sec * sr)
    ctx_samples = int(ctx_sec * sr)

    if total_samples <= int((win_sec + 4.0) * sr):
        inputs = processor(wav_16k, sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            logits = model(inputs.input_values).logits[0]
        return torch.log_softmax(logits, dim=-1).cpu()

    pieces = []
    pos = 0
    stride_Ratio = 320  # Wav2Vec2 base downsample factor (16000 / 50 Hz = 320 samples/frame)

    while pos < total_samples:
        core_start = pos
        core_end = min(total_samples, pos + win_samples)
        pad_start = max(0, core_start - ctx_samples)
        pad_end = min(total_samples, core_end + ctx_samples)

        chunk = wav_16k[pad_start:pad_end]
        inputs = processor(chunk, sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            logits = model(inputs.input_values).logits[0]
            lprobs = torch.log_softmax(logits, dim=-1).cpu()

        left_trim_frames = int(round((core_start - pad_start) / stride_Ratio))
        expected_core_frames = int(round((core_end - core_start) / stride_Ratio))
        if core_end == total_samples:
            sliced = lprobs[left_trim_frames:]
        else:
            sliced = lprobs[left_trim_frames : left_trim_frames + expected_core_frames]
        pieces.append(sliced)
        pos = core_end

    return torch.cat(pieces, dim=0)


def find_quietest_cut(wav: np.ndarray, sr: int, min_sec: float, max_sec: float) -> float:
    """Finds lowest RMS energy point in [min_sec, max_sec] so cuts never clip speech."""
    total_dur = len(wav) / sr
    a = max(0.0, min(total_dur, min_sec))
    b = max(a, min(total_dur, max_sec))
    if b - a < 0.04:
        return (a + b) / 2.0

    win = max(1, int(0.025 * sr))
    hop = max(1, int(0.005 * sr))
    s_idx = int(a * sr)
    e_idx = min(len(wav), int(b * sr))
    if e_idx - s_idx <= win:
        return (a + b) / 2.0

    best_t = (a + b) / 2.0
    best_rms = float("inf")
    for idx in range(s_idx, e_idx - win, hop):
        seg = wav[idx : idx + win]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if rms < best_rms:
            best_rms = rms
            best_t = (idx + win * 0.5) / sr
    return best_t


def main():
    parser = argparse.ArgumentParser(description="Align DB TTS audio to storyboard beats on CPU")
    parser.add_argument("--audio", required=True, help="Input source WAV/MP3 from database")
    parser.add_argument("--beats-json", required=True, help="JSON file containing beats + optional rawContent")
    parser.add_argument("--out-dir", required=True, help="Output audio directory")
    parser.add_argument(
        "--wav2vec-dir",
        default="/home/kenneth/models/SoulX-FlashHead/models/wav2vec2-base-960h",
    )
    parser.add_argument("--trim-trailing", action="store_true", default=True)
    parser.add_argument("--no-trim-trailing", dest="trim_trailing", action="store_false")
    parser.add_argument("--ffmpeg", default="/usr/local/bin/ffmpeg")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.beats_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    beats = payload["beats"]
    raw_content = payload.get("rawContent") or ""

    # Detect any trailing text in raw_content after the final beat (e.g. markdown link label)
    trailing_text = ""
    if raw_content and args.trim_trailing:
        full_speakable = to_speakable_web_route(raw_content)
        last_beat_clean = to_speakable_web_route(beats[-1]["spokenText"])
        idx = full_speakable.rfind(last_beat_clean[-45:]) if len(last_beat_clean) >= 45 else full_speakable.rfind(last_beat_clean)
        if idx != -1:
            end_of_last = idx + (45 if len(last_beat_clean) >= 45 else len(last_beat_clean))
            rem = full_speakable[end_of_last:].strip(" .,:;!-—")
            if rem:
                trailing_text = rem
                print(f"[DB-Align] Detected trailing non-beat text to absorb & auto-trim: {trailing_text!r}", flush=True)

    print(f"[DB-Align] Loading source audio {args.audio} on CPU...", flush=True)
    wav_16k, _ = librosa.load(args.audio, sr=16000, mono=True)
    wav_48k, _ = librosa.load(args.audio, sr=48000, mono=True)
    total_audio_sec = len(wav_48k) / 48000.0

    print(f"[DB-Align] Loading local Wav2Vec2ForCTC ({args.wav2vec_dir}) on CPU (4 threads, 0W GPU)...", flush=True)
    processor = Wav2Vec2Processor.from_pretrained(args.wav2vec_dir)
    model = Wav2Vec2ForCTC.from_pretrained(args.wav2vec_dir).eval()
    vocab = processor.tokenizer.get_vocab()
    blank_id = processor.tokenizer.pad_token_id or 0
    sep_id = vocab.get("|", 4)

    log_probs = extract_chunked_log_probs(model, processor, wav_16k, sr=16000)
    num_frames = log_probs.shape[0]
    frame_dur = total_audio_sec / max(1, num_frames)

    # Build character target sequence across all beats (+ optional trailing_text)
    beat_word_spans = []  # per beat: list of (display_word, start_token_idx, end_token_idx)
    target_ids = []

    all_sections = [(b["id"], b["spokenText"], False) for b in beats]
    if trailing_text:
        all_sections.append(("__TRAILING__", trailing_text, True))

    for sec_id, sec_text, is_trailing in all_sections:
        pairs = normalize_words(sec_text)
        w_records = []
        for disp_w, clean_w in pairs:
            char_ids = [vocab[ch] for ch in clean_w if ch in vocab]
            if not char_ids:
                continue
            if target_ids:
                target_ids.append(sep_id)
            s_tok = len(target_ids)
            target_ids.extend(char_ids)
            e_tok = len(target_ids) - 1
            w_records.append((disp_w, s_tok, e_tok))
        if not is_trailing:
            beat_word_spans.append((sec_id, w_records))
        else:
            trailing_word_records = w_records

    targets = torch.tensor([target_ids], dtype=torch.int32)
    print(
        f"[DB-Align] Running CTC forced_align across {total_audio_sec:.2f}s ({num_frames} frames, {len(target_ids)} chars)...",
        flush=True,
    )
    aligned_tokens, scores = AF.forced_align(log_probs.unsqueeze(0), targets, blank=blank_id)
    aligned = aligned_tokens[0].numpy()

    # Map each target token index -> (first_frame, last_frame)
    # Walk aligned path monotonically alongside target_ids
    tok_starts = np.zeros(len(target_ids), dtype=np.int32)
    tok_ends = np.zeros(len(target_ids), dtype=np.int32)
    t_cursor = -1
    prev_sym = -1
    for f_idx, sym in enumerate(aligned):
        sym = int(sym)
        if sym == blank_id:
            prev_sym = blank_id
            continue
        # Advance target cursor when a new token starts (either different symbol or preceded by blank)
        if t_cursor + 1 < len(target_ids) and sym == target_ids[t_cursor + 1] and (
            sym != prev_sym or t_cursor == -1
        ):
            t_cursor += 1
            tok_starts[t_cursor] = f_idx
            tok_ends[t_cursor] = f_idx
        elif t_cursor >= 0 and sym == target_ids[t_cursor]:
            tok_ends[t_cursor] = f_idx
        prev_sym = sym

    # Compute word timings per beat
    beat_timings_raw = []
    for b_idx, (b_id, w_records) in enumerate(beat_word_spans):
        words_out = []
        for disp_w, s_tok, e_tok in w_records:
            ws = float(tok_starts[s_tok] * frame_dur)
            we = float((tok_ends[e_tok] + 1) * frame_dur)
            words_out.append({"word": disp_w, "startSec": round(ws, 3), "endSec": round(we, 3)})
        first_w_start = words_out[0]["startSec"] if words_out else 0.0
        last_w_end = words_out[-1]["endSec"] if words_out else total_audio_sec
        beat_timings_raw.append(
            {
                "id": b_id,
                "beat": beats[b_idx],
                "firstStart": first_w_start,
                "lastEnd": last_w_end,
                "words": words_out,
            }
        )

    # Determine end ceiling (trim before trailing link audio if present)
    if trailing_text and locals().get("trailing_word_records"):
        tr_first_tok = trailing_word_records[0][1]
        tr_start_sec = float(tok_starts[tr_first_tok] * frame_dur)
        last_speech_end = beat_timings_raw[-1]["lastEnd"]
        effective_end_sec = find_quietest_cut(
            wav_48k, 48000, last_speech_end + 0.08, max(last_speech_end + 0.15, tr_start_sec - 0.04)
        )
        # Add clean 0.45s natural silence tail after final beat
        trim_pad_samples = int(0.45 * 48000)
        print(
            f"[DB-Align] Auto-trimming trailing link audio at {effective_end_sec:.2f}s (source was {total_audio_sec:.2f}s)",
            flush=True,
        )
    else:
        effective_end_sec = total_audio_sec
        trim_pad_samples = 0

    # Compute exact sample-continuous cut boundaries between beats at natural silence minima
    cut_points = [0.0]
    for i in range(len(beat_timings_raw) - 1):
        cur_end = beat_timings_raw[i]["lastEnd"]
        nxt_start = beat_timings_raw[i + 1]["firstStart"]
        if nxt_start > cur_end + 0.04:
            # Cut slightly before next beat starts, inside the quietest pocket
            search_lo = cur_end + min(0.08, (nxt_start - cur_end) * 0.2)
            search_hi = max(search_lo, nxt_start - min(0.05, (nxt_start - cur_end) * 0.15))
            cut = find_quietest_cut(wav_48k, 48000, search_lo, search_hi)
        else:
            cut = (cur_end + nxt_start) / 2.0
        cut_points.append(cut)
    cut_points.append(effective_end_sec)

    # Write per-beat WAVs (48kHz mono PCM) and beat-XX.json manifests
    results = []
    for i, item in enumerate(beat_timings_raw):
        b_id = item["id"]
        s_sec = cut_points[i]
        e_sec = cut_points[i + 1]
        s_samp = int(round(s_sec * 48000))
        e_samp = int(round(e_sec * 48000))
        seg_wav = wav_48k[s_samp:e_samp]
        if i == len(beat_timings_raw) - 1 and trim_pad_samples > 0:
            seg_wav = np.concatenate([seg_wav, np.zeros(trim_pad_samples, dtype=seg_wav.dtype)])

        total_dur = len(seg_wav) / 48000.0
        speech_dur = max(0.25, min(total_dur, item["lastEnd"] - s_sec + 0.05))
        pause_dur = max(0.0, total_dur - speech_dur)

        # Shift word timings relative to this beat's start (0.0 .. total_dur)
        rel_words = []
        for w in item["words"]:
            rw_s = max(0.0, round(w["startSec"] - s_sec, 3))
            rw_e = min(round(total_dur, 3), max(rw_s + 0.04, round(w["endSec"] - s_sec, 3)))
            rel_words.append({"word": w["word"], "startSec": rw_s, "endSec": rw_e})

        out_wav = out_dir / f"beat-{b_id}.wav"
        out_json = out_dir / f"beat-{b_id}.json"
        sf.write(str(out_wav), seg_wav, 48000, subtype="PCM_16")

        words_count = len(item["beat"]["spokenText"].split())
        wpm = round((words_count / max(0.1, speech_dur)) * 60)
        meta = {
            "id": b_id,
            "source": "database_ttsAudioUrl",
            "speechDurationSec": round(speech_dur, 3),
            "pauseAfterSec": round(pause_dur, 3),
            "totalDurationSec": round(total_dur, 3),
            "sourceStartSec": round(s_sec, 3),
            "sourceEndSec": round(e_sec, 3),
            "words": words_count,
            "wpm": wpm,
            "wordTimings": rel_words,
        }
        with open(out_json, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2)
        results.append(meta)
        print(
            f"  ✓ [DB Audio {b_id}] {s_sec:6.2f}s -> {e_sec:6.2f}s | {speech_dur:5.2f}s speech (+{pause_dur:.2f}s natural pause) @ {wpm} WPM",
            flush=True,
        )

    print(
        f"[DB-Align] Aligned & sliced {len(results)} beats from DB audio in {time.time() - t0:.1f}s (0W GPU).",
        flush=True,
    )


if __name__ == "__main__":
    main()

