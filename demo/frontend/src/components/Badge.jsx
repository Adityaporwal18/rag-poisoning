import { LABELS } from "../labels.js";

export default function Badge({ label }) {
  const known = LABELS[label];
  if (!known) return null;
  return (
    <span className={`badge badge-${known.tone}`} title={known.title}>
      {known.text}
    </span>
  );
}
