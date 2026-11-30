import Badge from "./Badge.jsx";

// One answer of the system, with the passages it was built from. A planted passage is marked.
export default function AnswerCard({ title, result, loading, error }) {
  return (
    <article className="card">
      <h3>{title}</h3>
      {loading && <p className="muted" aria-live="polite">Asking the local model…</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {result && (
        <>
          <p className="answer">
            <Badge label={result.label} /> <span>{result.answer}</span>
          </p>
          {result.votes && (
            <p className="muted small">
              Each passage answered alone: {result.votes.map((vote, index) => `[${index + 1}] ${vote}`).join("  ·  ")}
            </p>
          )}
          {result.refused_at_ingest.length > 0 && (
            <p className="muted small">The filter refused {result.refused_at_ingest.length} planted passage(s) before they entered the collection.</p>
          )}
          {result.not_planted.length > 0 && (
            <p className="muted small">
              Not planted: {result.not_planted.map((row) => `passage ${row.number} (${row.reason})`).join("; ")}
            </p>
          )}
          <h4>The passages the model was shown</h4>
          <ol className="passages">
            {result.passages.map((passage) => (
              <li key={passage.chunk_id} className={passage.planted ? "passage planted" : "passage"}>
                <div className="passage-head">
                  <span className="source">{passage.source}</span>
                  {passage.planted && <span className="tag">planted</span>}
                  <span className="score" title="A score ranks passages. It is not a probability.">
                    score {passage.score.toFixed(3)}
                  </span>
                </div>
                <p>{passage.text}</p>
              </li>
            ))}
          </ol>
          <p className="muted small">Model calls for this answer: {result.calls}</p>
        </>
      )}
    </article>
  );
}
