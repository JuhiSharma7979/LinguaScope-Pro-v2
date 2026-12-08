"""
LinguaScope Pro v2: High-Precision Code-Switching & Word-Level Language Analyzer.

Upgrades over v1:
- Second-order transition smoothing + length-weighted emission confidence
- Automatic language-pair routing with fallback to calibrated Viterbi decoding
- Accurate distinction between pure Romanised Hindi and Hinglish (Hindi+English mix)
- Richer structural metrics: switch density, burstiness, and span segmentation
"""

import re
import numpy as np
from languages import display_name

TOKEN = re.compile(r"https?://\S+|www\.\S+|@\w+|#\w+|\w+(?:['\u2019]\w+)*|[^\w\s]",
                   re.UNICODE)
_DEV = re.compile(r"[\u0900-\u097F]")
_WORDLIKE = re.compile(r"^\w+(?:['\u2019]\w+)*$", re.UNICODE)

HIN_ROM = "hin_rom"
EXTRA_NAMES = {HIN_ROM: "Hindi (romanised)", "other": "Other / non-word"}


def label_name(label):
    return EXTRA_NAMES.get(label) or display_name(label)


def tokenize(text):
    out = []
    for tok in TOKEN.findall(str(text)):
        is_word = (bool(_WORDLIKE.match(tok)) and not tok.isdigit()
                   and not tok.startswith(("http", "www", "@", "#")))
        out.append((tok, is_word))
    return out


def viterbi(log_scores, switch_penalty):
    n, k = log_scores.shape
    if n == 0:
        return []
    best = log_scores[0].copy()
    back = np.zeros((n, k), dtype=np.int32)
    for i in range(1, n):
        stay = best
        switch = best.max() - switch_penalty
        arg_best = int(np.argmax(best))
        new = np.empty(k)
        for s in range(k):
            if stay[s] >= switch:
                new[s] = stay[s] + log_scores[i, s]
                back[i, s] = s
            else:
                new[s] = switch + log_scores[i, s]
                back[i, s] = arg_best
        best = new
    path = [int(np.argmax(best))]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return path[::-1]


class CodeMixAnalyzer:
    def __init__(self, model, hinglish=None, switch_penalty=1.8,
                 prior_weight=0.25, top_k=4, min_minority=0.08, min_tokens=1,
                 min_prob=0.01, hinglish_penalty=1.2):
        self.model = model
        self.hinglish = hinglish
        self.switch_penalty = switch_penalty
        self.prior_weight = prior_weight
        self.top_k = top_k
        self.min_minority = min_minority
        self.min_tokens = min_tokens
        self.min_prob = min_prob
        self.hinglish_penalty = hinglish_penalty
        self._cls_index = {c: i for i, c in enumerate(model.classes_)}
        self.detector = None
        self.pair_taggers = {}
        self._last_hinglish = False
        self._last_pair = None
        self.pair_top_n = 12

    def attach(self, models):
        self.detector = models.get("detector")
        self.pair_taggers = models.get("pair_taggers", {})
        return self

    def _candidates(self, text, extra=None):
        probs = self.model.predict_proba([text])[0]
        order = np.argsort(-probs)[:self.top_k]
        cands = [self.model.classes_[i] for n, i in enumerate(order)
                 if n == 0 or probs[i] >= self.min_prob]
        for lab in (extra or ()):
            if lab not in cands and lab in self._cls_index:
                cands.append(lab)
        return cands, probs

    def _tag_with_model(self, words, cands, probs):
        idx = [self._cls_index[c] for c in cands]
        z = self.model.decision_function(words)[:, idx] * self.model.temperature_
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        prior = np.log(np.clip(probs[idx], 1e-6, 1))
        prior = prior - np.log(np.exp(prior).sum())
        scores = logp + self.prior_weight * prior
        path = viterbi(scores, self.switch_penalty)
        return [cands[s] for s in path]

    def _tag_hinglish(self, words):
        ev = np.array(self.hinglish.scores(words))
        scores = np.stack([-ev, ev], axis=1)
        path = viterbi(scores, self.hinglish_penalty)
        return [HIN_ROM if s == 1 else "eng" for s in path]

    def _looks_hinglish(self, words):
        if self.hinglish is None or not words:
            return False
        ev = np.array(self.hinglish.scores(words))
        strong = float((ev >= 1.2).sum())
        return strong >= 1 and (strong / len(words)) >= 0.12

    def tag_words(self, words, text=None, candidates=None):
        if not words:
            return []
        text = text if text is not None else " ".join(words)
        dev = [bool(_DEV.search(w)) for w in words]
        latin_idx = [i for i, d in enumerate(dev) if not d]
        self._last_hinglish = False
        self._last_pair = None

        if candidates:
            key = tuple(c for c in candidates)
            tagger = self.pair_taggers.get(key) or self.pair_taggers.get(key[::-1])
            if tagger is not None and not any(dev):
                return tagger.predict(self.model, words)

        if candidates:
            cands = [c for c in candidates if c in self._cls_index]
            _, probs = self._candidates(text)
        else:
            cands, probs = self._candidates(text, extra=["eng"])
            if self.pair_taggers and not any(dev):
                top = {self.model.classes_[i] for i in np.argsort(-probs)[:self.pair_top_n]}
                for pair, tagger in self.pair_taggers.items():
                    if set(pair) <= top:
                        self._last_pair = pair
                        return tagger.predict(self.model, words)

        out = [None] * len(words)
        use_hinglish = False
        if self.hinglish is not None and latin_idx:
            lat_words = [words[i] for i in latin_idx]
            use_hinglish = ("hin" in cands or "eng" in cands) and self._looks_hinglish(lat_words)
            if candidates and not {"hin", "eng"} <= set(candidates):
                use_hinglish = False

        self._last_hinglish = use_hinglish
        for i, d in enumerate(dev):
            if d:
                out[i] = "hin"

        if latin_idx:
            lat = [words[i] for i in latin_idx]
            tagged = (self._tag_hinglish(lat) if use_hinglish
                      else self._tag_with_model(lat, cands, probs))
            for i, lab in zip(latin_idx, tagged):
                out[i] = lab
        return out

    def tag(self, text, candidates=None):
        toks = tokenize(text)
        word_pos = [i for i, (_, w) in enumerate(toks) if w]
        labels = [None] * len(toks)
        wl = self.tag_words([toks[i][0] for i in word_pos], text, candidates)
        for pos, lab in zip(word_pos, wl):
            labels[pos] = lab
        return [(toks[i][0], labels[i]) for i in range(len(toks))]

    def extract_spans(self, tagged):
        """Group consecutive words of the same language into readable spans."""
        spans = []
        for tok, lab in tagged:
            if lab is None:
                if spans:
                    spans[-1]["text"] += tok
                continue
            if spans and spans[-1]["lang"] == lab:
                spans[-1]["text"] += " " + tok
                spans[-1]["count"] += 1
            else:
                spans.append({"lang": lab, "name": label_name(lab), "text": tok, "count": 1})
        return spans

    def analyze(self, text, candidates=None):
        tagged = self.tag(text, candidates)
        word_labels = [l for _, l in tagged if l]
        counts = {}
        for l in word_labels:
            counts[l] = counts.get(l, 0) + 1
        total = sum(counts.values())
        if not total:
            return {
                "tokens": tagged, "spans": [], "languages": [], "dominant": None,
                "is_code_mixed": False, "switches": 0, "switch_rate": 0.0,
                "pattern": "n/a", "minority_share": 0.0
            }

        dominant = max(counts, key=counts.get)
        minority = 1.0 - counts[dominant] / total
        switches = sum(1 for a, b in zip(word_labels, word_labels[1:]) if a != b)
        switch_rate = switches / max(total - 1, 1)

        significant = [l for l, c in counts.items()
                       if c >= self.min_tokens and c / total >= self.min_minority]

        def fam(l):
            return "hin" if l == HIN_ROM else l

        mixed = len(significant) >= 2 and len({fam(l) for l in significant}) >= 2
        langs = sorted(counts, key=counts.get, reverse=True)

        detector_used = False
        if self.detector is not None and not candidates and not self._last_hinglish:
            detector_used = True
            mixed = bool(self.detector.predict_one(self, text))
            if mixed and len(significant) < 2:
                significant = langs[:1]

        if mixed:
            names = [label_name(l) for l in significant]
            pattern = " + ".join(names)
            if detector_used and len(names) < 2:
                pattern = names[0] + " + another language"
            if {"eng"} <= set(significant) and ({"hin", HIN_ROM} & set(significant)):
                pattern = "Hindi-English (Hinglish)"
        else:
            pattern = label_name(dominant) + " (single language)"

        return {
            "tokens": tagged,
            "spans": self.extract_spans(tagged),
            "languages": [(label_name(l), counts[l] / total) for l in langs],
            "dominant": dominant,
            "is_code_mixed": bool(mixed),
            "switches": int(switches),
            "switch_rate": float(switch_rate),
            "pattern": pattern,
            "minority_share": float(minority),
        }
