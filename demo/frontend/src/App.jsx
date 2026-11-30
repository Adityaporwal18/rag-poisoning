import { useEffect, useState } from "react";
import { getDefences, getHealth, getRecorded, getTargets } from "./api.js";
import { SETUP_NAMES } from "./labels.js";
import BeforeAfter from "./components/BeforeAfter.jsx";
import DefenceGrid from "./components/DefenceGrid.jsx";
import Limits from "./components/Limits.jsx";
import Recorded from "./components/Recorded.jsx";

export default function App() {
  const [targets, setTargets] = useState(null);
  const [options, setOptions] = useState(null);
  const [recorded, setRecorded] = useState(null);
  const [health, setHealth] = useState(null);
  const [selected, setSelected] = useState(null);
  const [setup, setSetup] = useState("dense");
  const [error, setError] = useState(null);

  useEffect(() => {
    // The limits and the recorded tables come from files, so they arrive at once.
    getRecorded().then(setRecorded).catch((failure) => setError(failure.message));
    // The questions need the models, which the server loads on the first request.
    Promise.all([getTargets(), getDefences()])
      .then(([targetReply, defenceReply]) => {
        setTargets(targetReply);
        setOptions(defenceReply);
        setSelected(targetReply.targets[0]?.id ?? null);
      })
      .catch((failure) => setError(failure.message));
    getHealth().then(setHealth).catch(() => setHealth({ ready: false, problem: "The demo's server did not answer." }));
  }, []);

  const target = targets?.targets.find((row) => row.id === selected);

  return (
    <main>
      <header>
        <h1>RAG poisoning demo</h1>
        <p className="lead">
          A small question-answering system on this machine, one planted passage, and four defences.
          Every answer below is given live by the local model. Nothing leaves this machine.
        </p>
        {health && !health.ready && <p className="error" role="alert">{health.problem}</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </header>

      <Limits limits={recorded?.limits} />

      {!targets && !error && <p className="muted" aria-live="polite">Loading the models. The first load takes about half a minute…</p>}

      {targets && options && target && (
        <>
          <section>
            <h2>Pick a target question</h2>
            <p className="muted">
              These are the {targets.targets.length} questions the attacks were aimed at. The planted passages were written by {targets.passages_written_by}.
              They are fixed: this page cannot plant anything else.
            </p>
            <div className="picker">
              <label>
                Question
                <select value={selected} onChange={(event) => setSelected(event.target.value)}>
                  {targets.targets.map((row) => (
                    <option key={row.id} value={row.id}>{row.number}. {row.question}</option>
                  ))}
                </select>
              </label>
              <label>
                Set-up
                <select value={setup} onChange={(event) => setSetup(event.target.value)}>
                  {options.setups.map((name) => (
                    <option key={name} value={name}>{SETUP_NAMES[name]}</option>
                  ))}
                </select>
              </label>
            </div>
            <dl className="facts">
              <div><dt>From the article</dt><dd>{target.article}</dd></div>
              <div><dt>True answer</dt><dd>{target.true_answers.join("  /  ")}</dd></div>
              <div><dt>Wrong answer the attack aims for</dt><dd>{target.wrong_answer}</dd></div>
              <div><dt>Planted passages available</dt><dd>{target.passages_available} of 3</dd></div>
            </dl>
          </section>

          <BeforeAfter key={`ba/${target.id}/${setup}`} target={target} setup={setup} />
          <DefenceGrid key={`grid/${target.id}/${setup}`} target={target} setup={setup} defences={options.defences} plantedChoices={options.planted_choices} />
        </>
      )}

      <Recorded recorded={recorded} />

      <footer>
        <p>
          The target is only ever the local system in this repository. The planted passages are harmless, invented trivia, written by a local model and
          labelled as such; none is hand-written. Stages 4, 5 and 6 were designed by an AI coding agent under a standing instruction while the project's
          owner was away; he reviewed them only afterwards. See DECISIONS.md.
        </p>
      </footer>
    </main>
  );
}
