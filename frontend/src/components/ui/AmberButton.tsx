import type { ButtonHTMLAttributes } from "react";
export function AmberButton({ className = "", ...props }: ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      {...props}
      className={`font-medium rounded-md px-4 py-2 text-canvas bg-amber hover:bg-amber/90 disabled:opacity-40 disabled:cursor-not-allowed transition-colors ${className}`}
    />
  );
}
export function GhostButton({ className = "", ...props }: ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      {...props}
      className={`mono-num text-sm uppercase tracking-wider rounded-md px-3 py-2 text-cream-muted hover:text-amber border border-rim hover:border-amber/40 transition-colors ${className}`}
    />
  );
}
