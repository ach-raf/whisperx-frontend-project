export function Timecode({ seconds, className = "" }: { seconds: number | null | undefined; className?: string }) {
  const s = Math.max(0, seconds ?? 0);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = Math.floor(s % 60);
  const ms = Math.floor((s - Math.floor(s)) * 1000);
  const pad = (n: number, l = 2) => String(n).padStart(l, "0");
  return (
    <span className={`mono-num text-cream ${className}`}>
      {h > 0 ? `${pad(h)}:` : ""}{pad(m)}:{pad(sec)}.{pad(ms, 3)}
    </span>
  );
}
export function Clock({ seconds }: { seconds: number }) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return <span className="mono-num">{String(m).padStart(2, "0")}:{String(s).padStart(2, "0")}</span>;
}
