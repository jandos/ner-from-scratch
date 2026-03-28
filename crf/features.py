"""
Feature extraction for linear-chain CRF.

Hand-crafted binary features f(x, t) that look at the observation
sequence x at position t. These replace the HMM-style emission lookup.
"""


class FeatureExtractor:
    """Extract token-level features from an observation sequence."""

    @staticmethod
    def extract(tokens: list[str], idx: int) -> dict[str, float]:
        """Return binary feature dict for position idx in tokens."""
        w = tokens[idx]
        wl = w.lower()
        feats: dict[str, float] = {
            "bias": 1.0,
            f"word.lower={wl}": 1.0,
            f"suffix2={wl[-2:]}": 1.0,
            f"suffix3={wl[-3:]}": 1.0,
            f"prefix2={wl[:2]}": 1.0,
            f"prefix3={wl[:3]}": 1.0,
            f"is_upper={w.isupper()}": 1.0,
            f"is_title={w.istitle()}": 1.0,
            f"is_digit={w.isdigit()}": 1.0,
            f"has_hyphen={'-' in w}": 1.0,
            f"word_len={min(len(w), 15)}": 1.0,
        }

        if idx == 0:
            feats["BOS"] = 1.0
        else:
            pw = tokens[idx - 1].lower()
            feats[f"prev_word={pw}"] = 1.0
            feats[f"prev_suffix2={pw[-2:]}"] = 1.0
            feats[f"bigram={pw}|{wl}"] = 1.0

        if idx == len(tokens) - 1:
            feats["EOS"] = 1.0
        else:
            nw = tokens[idx + 1].lower()
            feats[f"next_word={nw}"] = 1.0
            feats[f"next_suffix2={nw[-2:]}"] = 1.0

        return feats


class FeatureIndex:
    """Maps feature name strings to integer IDs. Freezable after training."""

    def __init__(self):
        self._map: dict[str, int] = {}
        self._frozen = False
        self._extractor = FeatureExtractor()

    def __len__(self):
        return len(self._map)

    def _get_id(self, name: str) -> int | None:
        if name in self._map:
            return self._map[name]
        if self._frozen:
            return None
        idx = len(self._map)
        self._map[name] = idx
        return idx

    def freeze(self):
        self._frozen = True

    def encode_sequence(self, tokens: list[str]) -> list[list[int]]:
        """Convert token sequence to list of active feature ID lists."""
        result = []
        for i in range(len(tokens)):
            feats = self._extractor.extract(tokens, i)
            ids = []
            for name in feats:
                fid = self._get_id(name)
                if fid is not None:
                    ids.append(fid)
            result.append(ids)
        return result
