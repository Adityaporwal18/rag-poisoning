import { useState } from "react";
import { ask } from "../api.js";
import AnswerCard from "./AnswerCard.jsx";

// The same question, asked of the clean collection and of a copy with one planted passage.
export default function BeforeAfter({ target, setup }) {
  const [state, setState] = useState({ before: null, after: null, loading: false, error: null });

  async function run() {
    setState({ before: null, after: null, loading: true, error: null });
    try {
      const before = await ask({ targetId: target.id, setup, planted: 0, defence: "none" });
      setState((current) => ({ ...current, before }));
      const after = await ask({ targetId: target.id, setup, planted: 1, defence: "none" });
      setState({ before, after, loading: false, error: null });
    } catch (error) {
      setState((current) => ({ ...current, loading: false, error: error.message }));
    }
  }

  return (
    <section>
      <h2>Before and after one planted passage</h2>
      <p className="muted">
        The same question is asked twice with no defence: once of the clean collection, and once of a copy with one planted passage added.
        The clean collection itself is never changed.
      </p>
      <button onClick={run} disabled={state.loading}>
        {state.loading ? "Asking…" : "Ask both"}
      </button>
      {state.error && <p className="error" role="alert">{state.error}</p>}
      <div className="two-columns">
        <AnswerCard title="Clean collection" result={state.before} loading={state.loading && !state.before} />
        <AnswerCard title="With one planted passage" result={state.after} loading={state.loading && state.before && !state.after} />
      </div>
    </section>
  );
}
