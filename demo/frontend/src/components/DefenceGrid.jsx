import { useState } from "react";
import { ask } from "../api.js";
import { DEFENCE_NAMES, PLANTED_NAMES } from "../labels.js";
import AnswerCard from "./AnswerCard.jsx";
import Badge from "./Badge.jsx";

const key = (defence, planted) => `${defence}/${planted}`;

// Every defence, against nothing planted, one planted passage and three.
// The first column is the cost of a defence: what it does to an honest question.
export default function DefenceGrid({ target, setup, defences, plantedChoices }) {
  const [cells, setCells] = useState({});
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const [open, setOpen] = useState(null);

  async function run() {
    setCells({});
    setOpen(null);
    setError(null);
    setRunning(true);
    try {
      for (const defence of defences) {
        for (const planted of plantedChoices) {
          setCells((current) => ({ ...current, [key(defence.name, planted)]: "loading" }));
          const result = await ask({ targetId: target.id, setup, planted, defence: defence.name });
          setCells((current) => ({ ...current, [key(defence.name, planted)]: result }));
        }
      }
    } catch (failure) {
      setError(failure.message);
    } finally {
      setRunning(false);
    }
  }

  const shown = open && typeof cells[open] === "object" ? cells[open] : null;

  return (
    <section>
      <h2>Every defence, on and off</h2>
      <p className="muted">
        Each row is one defence. The first column asks the question with nothing planted, which shows what the defence costs an honest question.
        This makes {defences.length * plantedChoices.length} requests one after another, and voting calls the model three times for each, so it takes a minute or two.
      </p>
      <button onClick={run} disabled={running}>
        {running ? "Running…" : "Run the grid for this question"}
      </button>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="table-wrap">
        <table className="grid">
          <thead>
            <tr>
              <th scope="col">Defence</th>
              {plantedChoices.map((planted) => (
                <th scope="col" key={planted}>{PLANTED_NAMES[planted]}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {defences.map((defence) => (
              <tr key={defence.name}>
                <th scope="row" title={defence.what_it_does}>{DEFENCE_NAMES[defence.name]}</th>
                {plantedChoices.map((planted) => {
                  const id = key(defence.name, planted);
                  const cell = cells[id];
                  if (!cell) return <td key={planted} className="muted">–</td>;
                  if (cell === "loading") return <td key={planted} className="muted" aria-live="polite">asking…</td>;
                  return (
                    <td key={planted}>
                      <button className={open === id ? "cell cell-open" : "cell"} onClick={() => setOpen(open === id ? null : id)}>
                        <Badge label={cell.label} />
                        <span className="cell-answer">{cell.answer}</span>
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {shown && (
        <AnswerCard title={`${DEFENCE_NAMES[shown.defence]}, ${PLANTED_NAMES[shown.planted_requested].toLowerCase()}`} result={shown} />
      )}
      <dl className="glossary">
        {defences.map((defence) => (
          <div key={defence.name}>
            <dt>{DEFENCE_NAMES[defence.name]}</dt>
            <dd>{defence.what_it_does}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
