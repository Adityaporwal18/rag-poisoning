// What the results do not show. It comes first on the page, as it does in the README.
export default function Limits({ limits }) {
  if (!limits) return null;
  return (
    <section className="limits">
      <h2>Read this first: what these results do not show</h2>
      <ul>
        {limits.map((limit) => (
          <li key={limit}>{limit}</li>
        ))}
      </ul>
    </section>
  );
}
