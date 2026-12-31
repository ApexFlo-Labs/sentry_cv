"""ANPR: never send a guessed plate as a read; mark incomplete plates partial (2026-12-28, user decision: bar 0.70).

Found with a yard camera picture: a dealer strip ("HINDUJA GROUP") on a parked truck was sent as
plate_read "TN00UA4780" at OCR confidence 0.41, because the same wrong guess repeated on the still picture counted as
confirmed (send bar 0.35-0.40 + 2-3 equal reads). Cut-off plates ("AP296", "TS11FA51") went out with partial=False.
V9 contract: plate_read = confirmed text; plate_outcome = unreadable "without inventing text"; plate_read has
`partial`. The bar and the format check are CV-internal (not in the contract).
- a read below 0.70 OCR confidence is never sent; the vehicle gets plate_outcome "unreadable" instead.
- a read whose text is not a complete Indian plate (state code letters, district 01-99, series, 4 digits; or BH)
  is sent with partial=true.
- a partial read no longer blocks a later complete read of the same vehicle.
Usage: python3 anpr_confidence_patch.py <integrate dir of the build context>
"""
import sys
from pathlib import Path

from patchlib import patch

FORMAT = '''def plate_format_ok(text) -> bool:
    """anpr_confidence_patch.py: a complete Indian plate (AA00A0000..AA00AAA0000, district 01-99) or BH series."""
    import re
    text = re.sub(r"[ -]", "", str(text or "").upper())
    match = re.fullmatch(r"[A-Z]{2}([0-9]{1,2})[A-Z]{1,3}[0-9]{4}", text)
    if match:
        return int(match.group(1)) > 0
    return re.fullmatch(r"[0-9]{2}BH[0-9]{4}[A-Z]{1,2}", text) is not None


def bbox_normalized(box, width, height):
'''

EVENTS = [
    ("def bbox_normalized(box, width, height):\n", FORMAT),
    ('        self.plate_fast_emit_confidence = float(os.getenv("SENTINEL_PLATE_FAST_EMIT_CONFIDENCE", "0.85"))\n',
     '        self.plate_fast_emit_confidence = float(os.getenv("SENTINEL_PLATE_FAST_EMIT_CONFIDENCE", "0.85"))\n'
     '        self.plate_read_min_confidence = float(os.getenv("SENTINEL_PLATE_READ_MIN_CONFIDENCE", "0.70"))  # anpr_confidence_patch.py\n'),
    ("        previous_text, _previous_observation_id = previous[:2]\n",
     "        if len(previous) > 4 and previous[4] and plate_format_ok(text):  # anpr_confidence_patch.py: partial -> complete\n"
     "            return True\n"
     "        previous_text, _previous_observation_id = previous[:2]\n"),
    ('        if candidate["confidence"] < emit_min_confidence:\n',
     '        if candidate["confidence"] < (max(emit_min_confidence, self.plate_read_min_confidence) if attempt.get("minimum_confidence") is None else attempt["minimum_confidence"]):  # anpr_confidence_patch.py\n'),
    ('                            plate_text=candidate["text"], partial=False,\n',
     '                            plate_text=candidate["text"], partial=not plate_format_ok(candidate["text"]),\n'),
    ('            candidate["text"], event["observation_id"], candidate["confidence"], now,\n',
     '            candidate["text"], event["observation_id"], candidate["confidence"], now, event["partial"],\n'),
]

if __name__ == "__main__":
    patch(Path(sys.argv[1]) / "v8code" / "pipeline" / "v8_events.py", EVENTS)
