// A check that the page's components draw real data without an error, with no browser.
// It is run by `npm run check`, which reads check-data.json: replies saved from the real server.
import fs from "node:fs";
import { renderToStaticMarkup } from "react-dom/server";
import AnswerCard from "./components/AnswerCard.jsx";
import Limits from "./components/Limits.jsx";
import Recorded from "./components/Recorded.jsx";

const data = JSON.parse(fs.readFileSync(new URL("../check-data.json", import.meta.url), "utf-8"));
const problems = [];

function expect(name, html, ...wanted) {
  for (const text of wanted) {
    if (!html.includes(text)) problems.push(`${name}: the page does not show "${text}"`);
  }
}

const limits = renderToStaticMarkup(<Limits limits={data.recorded.limits} />);
expect("limits", limits, "Read this first", "weak attacker");

const recorded = renderToStaticMarkup(<Recorded recorded={data.recorded} />);
expect("recorded", recorded, "The recorded results", "runs/stage2_baseline.json", "hybrid+rerank");
for (const stage of ["stage3", "stage4", "stage5"]) {
  if (data.recorded[stage]) expect("recorded", recorded, data.recorded[stage].source);
}

for (const [name, reply] of Object.entries(data.asks)) {
  const card = renderToStaticMarkup(<AnswerCard title={name} result={reply} />);
  expect(name, card, "The passages the model was shown", "Model calls for this answer");
  for (const passage of reply.passages) {
    if (passage.planted) expect(name, card, "planted");
  }
}

if (problems.length) {
  console.error(problems.join("\n"));
  process.exit(1);
}
console.log(`The page's components drew ${Object.keys(data.asks).length} live answers and the recorded tables without an error.`);
