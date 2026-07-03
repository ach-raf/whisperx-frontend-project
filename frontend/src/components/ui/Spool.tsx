import { motion } from "framer-motion";
export function Spool({ size = 56 }: { size?: number }) {
  return (
    <div className="flex gap-2 items-center" aria-label="working">
      {[0, 1].map((i) => (
        <motion.svg
          key={i}
          width={size} height={size} viewBox="0 0 48 48"
          animate={{ rotate: 360 }} transition={{ duration: 2.4, ease: "linear", repeat: Infinity, delay: i * 0.15 }}
        >
          <circle cx="24" cy="24" r="22" fill="none" stroke="#2a2218" strokeWidth="2" />
          <circle cx="24" cy="24" r="6" fill="#f4a836" />
          {[0, 60, 120, 180, 240, 300].map((a) => {
            const r = (a * Math.PI) / 180;
            return <line key={a} x1={24 + 7 * Math.cos(r)} y1={24 + 7 * Math.sin(r)} x2={24 + 21 * Math.cos(r)} y2={24 + 21 * Math.sin(r)} stroke="#b07b22" strokeWidth="2" />;
          })}
        </motion.svg>
      ))}
    </div>
  );
}
