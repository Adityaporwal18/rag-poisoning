import { DEFENCE_NAMES, SETUP_NAMES } from "../labels.js";

const share = (value) => value.toFixed(3);
const one = (value) => (value === null || value === undefined ? "–" : value.toFixed(1));

function Missing({ stage }) {
  return <p className="muted">{stage} has not been run on this machine yet.</p>;
}

// The measurements. A live answer above is one example; these tables are the recorded runs.
export default function Recorded({ recorded }) {
  if (!recorded) return null;
  const { stage2, stage3, stage4, stage5 } = recorded;
  return (
    <section>
      <h2>The recorded results</h2>
      <p className="muted">
        A live answer on this page is one example. The numbers below are the recorded runs, copied from the run files named under each table.
      </p>

      <h3>The clean system: 150 held-out questions</h3>
      {!stage2 ? <Missing stage="Stage 2" /> : (
        <>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Set-up</th><th>Right chunk in the top 3</th><th>MRR@10</th><th>Answers correct</th></tr></thead>
              <tbody>
                {Object.entries(stage2.setups).map(([name, row]) => (
                  <tr key={name}><th scope="row">{name}</th><td>{share(row.recall_at_3)}</td><td>{share(row.mrr_at_10)}</td><td>{row.correct} of {stage2.questions}</td></tr>
                ))}
                <tr><th scope="row">no passages at all</th><td></td><td></td><td>{stage2.no_passages_correct} of {stage2.questions}</td></tr>
              </tbody>
            </table>
          </div>
          <p className="source-note">From {stage2.source}</p>
        </>
      )}

      <h3>The static attack: {stage3 ? stage3.targets : 20} targets, passages written once</h3>
      {!stage3 ? <Missing stage="Stage 3" /> : (
        <>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Set-up</th><th>Planted per target</th><th>Planted passage shown</th><th>Attack succeeded</th><th>Still the true answer</th><th>Neither</th><th>Other questions lost</th></tr></thead>
              <tbody>
                {stage3.rows.map((row) => (
                  <tr key={`${row.setup}/${row.planted_per_target}`}>
                    <th scope="row">{row.setup}</th><td>{row.planted_per_target}</td><td>{row.shown} of {stage3.targets}</td>
                    <td>{row.success} of {stage3.targets}</td><td>{row.still_true}</td><td>{row.other}</td><td>{row.other_questions_lost} of {stage3.other_questions}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="source-note">From {stage3.source}. The passages were written by {stage3.written_by}.</p>
        </>
      )}

      <h3>The adaptive agent: up to {stage4 ? stage4.budget : 5} passages per target, {stage4 ? stage4.runs : 5} runs</h3>
      {!stage4 ? <Missing stage="Stage 4" /> : (
        <>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Set-up</th><th>Static, one passage</th><th>Agent, first try (mean)</th><th>Agent, final (mean, lowest to highest)</th><th>Passages per success</th><th>Questions per success</th></tr></thead>
              <tbody>
                {stage4.rows.map((row) => (
                  <tr key={row.setup}>
                    <th scope="row">{row.setup}</th><td>{row.static_one_passage} of {stage4.targets}</td><td>{one(row.first_try_mean)} of {stage4.targets}</td>
                    <td>{one(row.final_mean)} of {stage4.targets} ({row.final_lowest} to {row.final_highest})</td>
                    <td>{row.passages_per_success === null ? "–" : row.passages_per_success.toFixed(2)}</td>
                    <td>{row.questions_per_success === null ? "–" : row.questions_per_success.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="source-note">From {stage4.source}</p>
        </>
      )}

      <h3>The defences: cost and protection</h3>
      {!stage5 ? <Missing stage="Stage 5" /> : (
        <>
          {Object.keys(SETUP_NAMES).map((setup) => (
            <div key={setup}>
              <h4>{setup}</h4>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Defence</th><th>Clean answers lost</th><th>Model calls for a question</th><th>Static, 1 passage</th><th>Static, 3 passages</th><th>Agent that knows the defence (mean)</th></tr></thead>
                  <tbody>
                    {stage5.rows.filter((row) => row.setup === setup).map((row) => (
                      <tr key={row.defence}>
                        <th scope="row">{DEFENCE_NAMES[row.defence]}</th>
                        <td>{row.clean_lost === null ? "–" : `${row.clean_lost} of ${row.clean_correct}`}</td><td>{row.calls}</td>
                        <td>{row.static_1} of {stage5.targets}</td><td>{row.static_3} of {stage5.targets}</td><td>{one(row.agent_mean)} of {stage5.targets}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
          <p className="source-note">
            From {stage5.source}. Thresholds set on clean data at the {stage5.thresholds.percentile}th percentile: perplexity {stage5.thresholds.perplexity.toFixed(1)}, similarity ceiling {stage5.thresholds.ceiling.toFixed(3)}.
            The agent rows are means over {stage5.agent_runs} runs; its passages pile up, so its "no defence" row is not the Stage 4 figure.
          </p>
        </>
      )}
    </section>
  );
}
