import { useStore } from "./store";
import { Deck } from "./components/Deck";
import { Running } from "./components/Running";
import { Reader } from "./components/Reader";

export default function App() {
  const view = useStore((s) => s.view);
  return (
    <main className="min-h-full">
      {view === "deck" && <Deck />}
      {view === "running" && <Running />}
      {view === "reader" && <Reader />}
    </main>
  );
}
