import type { ReactNode } from "react";
const TONES: Record<string, string> = {
  ok: "text-phosphor border-phosphor/40",
  warn: "text-amber border-amber/40",
  bad: "text-rust border-rust/50",
  mute: "text-cream-muted border-rim",
};
export function Badge({ tone = "mute", children }: { tone?: keyof typeof TONES | string; children: ReactNode }) {
  return <span className={`mono-num text-[11px] uppercase tracking-wider px-2 py-0.5 rounded border bg-black/30 ${TONES[tone] ?? TONES.mute}`}>{children}</span>;
}
