export function bytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}
export function languageName(code: string | null): string {
  if (!code) return "—";
  try { return new Intl.DisplayNames(["en"], { type: "language" }).of(code) ?? code; } catch { return code; }
}

/** Leaf filename without extension, e.g. "foo/bar.mkv" -> "bar". */
export function fileStem(name?: string | null): string {
  if (!name) return "transcript";
  const leaf = name.split(/[\\/]/).pop() || name;
  const dot = leaf.lastIndexOf(".");
  return dot > 0 ? leaf.slice(0, dot) || "transcript" : leaf || "transcript";
}
