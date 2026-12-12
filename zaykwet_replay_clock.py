import math

def replay_offset(clip_seconds, live_seconds):
    if not all(math.isfinite(x) and x >= 0 for x in (clip_seconds, live_seconds)):
        raise ValueError('Clock anchors must be nonnegative finite seconds')
    return live_seconds - clip_seconds
