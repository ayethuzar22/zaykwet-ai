"""OCR for visible, single-line `buyer: comment` overlays on recorded video."""
from dataclasses import dataclass
import re
import unicodedata
from difflib import SequenceMatcher
from collections import Counter
@dataclass(frozen=True)
class RawComment:
    comment_id: str
    buyer: str
    timestamp: float
    text: str


@dataclass(frozen=True)
class OCRConfig:
    interval_s: float = 1.0
    roi: tuple = (.12, .50, .80, .855)  # left, top, right, bottom fractions
    min_confidence: float = 35.0
    disappearance_s: float = 5.0
    language: str = 'mya+eng'
    executable: str = ''
    layout: str = 'replay'
    replay_offset_s: float | None = None


def parse_line(line):
    line = unicodedata.normalize('NFC', line).strip()
    m = re.fullmatch(r'([^:：]{1,80})[:：]\s*(\S.*)', line)
    return (m[1].strip(), m[2].strip()) if m else None


HEADER = re.compile(r"^(.+?)\s+(\d{1,3}):(\d{2})\s*$")


def parse_replay_lines(lines):
    """Only accept a timestamped header followed by a separate body."""
    pending = None
    for line in lines:
        line = unicodedata.normalize('NFC', line).strip()
        if not line:
            continue
        m = HEADER.fullmatch(line)
        if m:
            name = m[1].strip(' &()|')
            sec = int(m[3])
            pending = (name, int(m[2])*60+sec) if sec < 60 and sum(c.isalpha() for c in name) >= 3 else None
            continue
        if pending:
            if not re.search(r'\d+:\d{2}', line) and not re.search(r'write a comment|live chat|your replies', line, re.I):
                yield (*pending, line)
            pending = None


def name_key(name):
    return ''.join(c for c in unicodedata.normalize('NFC', name).casefold() if unicodedata.category(c)[0] in 'LMN')


def body_key(body):
    return ' '.join(unicodedata.normalize('NFC', body).casefold().split())


def consolidate_replay(records):
    """Merge observations of the same displayed event, never across timestamps."""
    groups = []
    for r in sorted(records, key=lambda r: (r['stamp'], -sum(r['bodies'].values()))):
        key = name_key(r['buyer'])
        candidates = [g for g in groups if g['stamp'] == r['stamp'] and
                      set(map(body_key, g['bodies'])) & set(map(body_key, r['bodies'])) and
                      (name_key(g['buyer']) == key or (len(key) >= 8 and
                       SequenceMatcher(None, name_key(g['buyer']), key).ratio() >= .88))]
        if len(candidates) == 1:
            g = candidates[0]
            g['bodies'].update(r['bodies'])
            g['first'] = min(g['first'], r['first'])
            g['last'] = max(g.get('last', g['first']), r.get('last', r['first']))
        else:
            groups.append({**r, 'bodies': Counter(r['bodies'])})
    return groups


def boxed_replay_lines(data, min_confidence=35):
    """Reconstruct spatial lines from word bounding boxes, not OCR reading order."""
    words = []
    for i, text in enumerate(data['text']):
        if text.strip() and float(data['conf'][i]) >= 0:
            x,y,w,h = (int(data[k][i]) for k in ('left','top','width','height'))
            words.append((x,y+h/2,h,text,float(data['conf'][i])))
    rows = []
    for word in sorted(words,key=lambda a:a[1]):
        candidates = [r for r in rows if abs(r[0][1]-word[1]) <= .45*max(r[0][2],word[2])]
        if candidates:
            min(candidates,key=lambda r:abs(r[0][1]-word[1])).append(word)
        else:
            rows.append([word])
    return [' '.join(w[3] for w in sorted(r)) for r in rows if sum(w[4] for w in r)/len(r)>=min_confidence]


def extract_video_comments(path, cfg=None):
    import cv2
    import pytesseract
    from pytesseract import Output
    cfg = cfg or OCRConfig()
    x1, y1, x2, y2 = cfg.roi
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 and cfg.interval_s > 0 and cfg.disappearance_s >= cfg.interval_s):
        raise ValueError('Invalid OCR region or sampling interval')
    if cfg.executable:
        pytesseract.pytesseract.tesseract_cmd = cfg.executable
    try:
        langs = pytesseract.get_languages(config='')
    except pytesseract.TesseractNotFoundError as e:
        raise RuntimeError('Install Tesseract and set its executable path') from e
    if not set(cfg.language.split('+')).issubset(langs):
        raise RuntimeError('Install mya and eng Tesseract traineddata')
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not fps or fps <= 0:
            raise ValueError('OCR requires a readable video, not audio')
        step = max(1, round(fps * cfg.interval_s))
        seen, result = {}, []
        replay = {}
        previous_gray = None
        last_ocr = -float("inf")
        frame_index = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            idx = frame_index
            frame_index += 1
            if idx % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            t = idx / fps
            h, w = frame.shape[:2]
            crop = frame[int(y1*h):int(y2*h), int(x1*w):int(x2*w)]
            if not crop.size:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            if cfg.layout == 'replay':
                # Skip near-identical crops, but refresh periodically.
                if previous_gray is not None and t-last_ocr < 3 and cv2.absdiff(previous_gray, gray).mean() < 1.0:
                    continue
                previous_gray = gray.copy()
                last_ocr = t
                frame_votes = set()
                for variant in (255-gray, gray):
                    data = pytesseract.image_to_data(variant, lang=cfg.language, config='--psm 6', output_type=Output.DICT)
                    for buyer, stamp, body in parse_replay_lines(boxed_replay_lines(data, cfg.min_confidence)):
                        observation = (name_key(buyer), stamp, body_key(body))
                        if observation in frame_votes:
                            continue
                        frame_votes.add(observation)
                        key = (name_key(buyer), stamp)
                        record = replay.setdefault(key, {'buyer': buyer, 'stamp': stamp, 'first': t, 'bodies': {}, 'last': t})
                        record['last'] = t
                        votes = record['bodies']
                        votes[body] = votes.get(body, 0) + 1
                continue
            data = pytesseract.image_to_data(gray, lang=cfg.language, config='--psm 6', output_type=Output.DICT)
            lines = {}
            for i, word in enumerate(data['text']):
                if word.strip() and float(data['conf'][i]) >= 0:
                    key = tuple(data[k][i] for k in ('block_num','par_num','line_num'))
                    lines.setdefault(key, []).append((word, float(data['conf'][i])))
            for words in lines.values():
                if sum(c for _, c in words)/len(words) < cfg.min_confidence:
                    continue
                parsed = parse_line(' '.join(w for w, _ in words))
                if not parsed:
                    continue
                buyer, text = parsed
                key = (buyer.casefold(), text.casefold())
                if t - seen.get(key, -float('inf')) > cfg.disappearance_s:
                    result.append(RawComment(f'ocr-{len(result)+1}', buyer, t, text))
                seen[key] = t
        if cfg.layout == 'replay':
            for record in consolidate_replay(replay.values()):
                body = max(record['bodies'], key=record['bodies'].get)
                stamp = record['stamp']
                # Unknown clock alignment must never be used for automatic time matching.
                t = stamp - cfg.replay_offset_s if cfg.replay_offset_s is not None else record['first']
                result.append(RawComment(f'ocr-{len(result)+1}', record['buyer'], t, body))
        return result
    finally:
        cap.release()
