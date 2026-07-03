import { motion } from "framer-motion";
export function VUMeter({ active }: { active: boolean }) {
  const bars = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
  return (
    <div className="flex items-end gap-[3px] h-8">
      {bars.map((i) => (
        <motion.span
          key={i}
          className="w-[5px] rounded-sm bg-amber/70"
          animate={active ? { height: [4, 8 + ((i * 3) % 24), 6, 18 + ((i * 5) % 12), 4] } : { height: 4 }}
          transition={active ? { duration: 1.1, repeat: Infinity, ease: "easeInOut", delay: i * 0.06 } : { duration: 0.3 }}
          style={{ height: 4 }}
        />
      ))}
    </div>
  );
}
