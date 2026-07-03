import type { Cue } from "../api/types";

/** Index of the cue active at time t (the last cue whose start <= t), or -1. */
export function activeCueAt(cues: Cue[], t: number): number {
  if (cues.length === 0) return -1;
  let lo = 0, hi = cues.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (cues[mid].start <= t) { ans = mid; lo = mid + 1; }
    else hi = mid - 1;
  }
  return ans;
}

/** Deterministic speaker -> hue (0..360) for stable per-speaker colors. */
export function speakerHue(speaker: string | null | undefined): number | null {
  if (!speaker) return null;
  let h = 0;
  for (let i = 0; i < speaker.length; i++) h = (h * 31 + speaker.charCodeAt(i)) % 360;
  return (h % 240) + 20; // warm-ish band
}
