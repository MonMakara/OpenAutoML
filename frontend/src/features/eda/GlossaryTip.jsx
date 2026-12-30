import { EDA_GLOSSARY } from "./glossaryTerms.js";

function GlossaryTip({ terms = [] }) {
  const entries = terms.map((key) => EDA_GLOSSARY[key]).filter(Boolean);
  if (!entries.length) return null;

  return (
    <section className="card" aria-label="Beginner glossary">
      <h3>Quick Guide to Statistical Terms</h3>
      {entries.map((entry) => (
        <details key={entry.term} className="eda-glossary-details">
          <summary>
            {entry.term}: {entry.summary}
          </summary>
          <p>{entry.details}</p>
        </details>
      ))}
    </section>
  );
}

export default GlossaryTip;
