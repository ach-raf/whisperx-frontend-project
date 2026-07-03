import type { ReactNode } from "react";
export function Panel({ title, children, className = "" }: { title?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`panel p-5 ${className}`}>
      {title && <h2 className="font-serif text-amber text-lg mb-3 tracking-wide">{title}</h2>}
      {children}
    </section>
  );
}
