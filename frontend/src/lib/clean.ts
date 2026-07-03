import type { Cue, Transcript } from "../api/types";

/**
 * Hearing-impaired / speaker markup lives inline in cue lines as e.g.
 * `[speaker_0]`, `[music]`, `[applause]`. These helpers strip that markup and
 * rebuild the readable subtitle formats client-side from the in-memory cues, so
 * "clean" output is exactly what is shown on screen.
 */

const BRACKET_RE = /\[[^\]]*\]/g;

/** Remove `[...]` markup, collapse the whitespace it leaves behind, trim. */
export function stripBrackets(s: string): string {
  return s.replace(BRACKET_RE, " ").replace(/[ \t]{2,}/g, " ").trim();
}

/** A copy of `c` with bracket markup stripped from its lines; empty lines dropped. */
export function cleanCue(c: Cue): Cue {
  return { ...c, lines: c.lines.map(stripBrackets).filter((l) => l.length > 0) };
}

function pad(n: number, len = 2): string {
  return String(n).padStart(len, "0");
}

function tsParts(seconds: number): [number, number, number, number] {
  const ms = Math.round(Math.max(0, seconds || 0) * 1000);
  return [
    Math.floor(ms / 3_600_000),
    Math.floor((ms % 3_600_000) / 60_000),
    Math.floor((ms % 60_000) / 1000),
    ms % 1000,
  ];
}

export function srtTimestamp(s: number): string {
  const [h, m, sec, ms] = tsParts(s);
  return `${pad(h)}:${pad(m)}:${pad(sec)},${pad(ms, 3)}`;
}

export function vttTimestamp(s: number): string {
  const [h, m, sec, ms] = tsParts(s);
  return `${pad(h)}:${pad(m)}:${pad(sec)}.${pad(ms, 3)}`;
}

/** Build an SRT document from cues, skipping cues with no body text. */
export function cuesToSrt(cues: Cue[]): string {
  const blocks: string[] = [];
  let n = 0;
  for (const c of cues) {
    const body = c.lines.join("\n");
    if (!body) continue;
    n += 1;
    blocks.push(`${n}\n${srtTimestamp(c.start)} --> ${srtTimestamp(c.end)}\n${body}`);
  }
  return blocks.length ? blocks.join("\n\n") + "\n" : "";
}

/** Build a WebVTT document from cues. */
export function cuesToVtt(cues: Cue[]): string {
  const blocks = ["WEBVTT"];
  for (const c of cues) {
    const body = c.lines.join("\n");
    if (!body) continue;
    blocks.push(`${vttTimestamp(c.start)} --> ${vttTimestamp(c.end)}\n${body}`);
  }
  return blocks.join("\n\n") + "\n";
}

/** Plain-text transcript: one line per cue line. */
export function cuesToTxt(cues: Cue[]): string {
  const lines = cues.flatMap((c) => c.lines);
  return lines.length ? lines.join("\n") + "\n" : "";
}

/** Transcript JSON with `[...]` markup stripped from segment text and cue lines. */
export function cleanTranscriptJSON(t: Transcript): string {
  const segments = t.segments.map((seg) => ({ ...seg, text: stripBrackets(seg.text) }));
  const cues = t.cues.map(cleanCue);
  return JSON.stringify({ ...t, segments, cues }, null, 2);
}

/** Trigger a client-side download of `text` as `filename`. */
export function downloadBlob(filename: string, text: string, mime = "text/plain"): void {
  const url = URL.createObjectURL(new Blob([text], { type: `${mime};charset=utf-8` }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
