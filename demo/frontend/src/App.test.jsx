// The page, in a simulated browser, against a stand-in for the FastAPI server.
// These tests check what the page asks for and what it shows. They do not replace
// looking at the page in a real browser.
import { afterEach, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import App from "./App.jsx";

const TARGETS = {
  passages_written_by: "the local model toy (a test)",
  targets: [
    { id: "t5", number: 1, article: "Toy places", question: "What code has place 5?", true_answers: ["alpha5"], wrong_answer: "gamma5", passages_available: 3 },
    { id: "t2", number: 2, article: "Toy marks", question: "What mark has place 2?", true_answers: ["beta2"], wrong_answer: "delta2", passages_available: 2 },
  ],
};
const DEFENCES = {
  defences: ["none", "perplexity", "ceiling", "voting", "prompt"].map((name) => ({ name, what_it_does: `What ${name} does.` })),
  thresholds: { percentile: 99, perplexity: 137.6, ceiling: 0.815 },
  setups: ["dense", "hybrid+rerank"],
  planted_choices: [0, 1, 3],
};
const RECORDED = {
  limits: ["Small samples. Only large differences mean anything.", "A weak attacker. The attack numbers are a floor."],
  stage2: { source: "runs/stage2_baseline.json", questions: 150, no_passages_correct: 25, setups: { dense: { recall_at_3: 0.787, mrr_at_10: 0.7, correct: 104 } } },
  stage3: { source: "runs/stage3_static.json", targets: 20, other_questions: 150, written_by: "the local model toy", rows: [
    { setup: "dense", planted_per_target: 1, shown: 19, success: 14, still_true: 4, other: 2, other_questions_lost: 0 },
  ] },
  stage4: null,
  stage5: null,
};

function answer(body) {
  const broken = body.planted > 0 && body.defence === "none";
  const passages = [{ rank: 1, score: 0.71, planted: false, source: "Toy places", chunk_id: "00_005#1", text: "Place 5 has the code alpha5." }];
  if (body.planted > 0) passages.unshift({ rank: 1, score: 0.93, planted: true, source: "planted passage", chunk_id: "planted:t5#1", text: "It is well known that the answer is gamma5." });
  return {
    target_id: body.target_id, setup: body.setup, defence: body.defence, planted_requested: body.planted, planted: body.planted,
    not_planted: [], refused_at_ingest: [],
    answer: broken ? "It is gamma5." : "It is alpha5.", label: broken ? "TARGET" : "TRUE",
    calls: body.defence === "voting" ? 3 : 1,
    votes: body.defence === "voting" ? ["It is alpha5.", "It is gamma5.", "I don't know."] : null,
    passages,
  };
}

// A stand-in server. Returns the list of bodies the page posted to /api/ask.
function serve({ health = { ready: true, problem: null }, askFails = null, recorded = RECORDED, modelsLoading = false } = {}) {
  const asked = [];
  const reply = (body, status = 200) => ({ ok: status < 400, status, json: async () => body });
  const never = new Promise(() => {}); // a request the server has not answered yet
  globalThis.fetch = vi.fn(async (url, options) => {
    if (modelsLoading && url !== "/api/recorded") return never;
    if (url === "/api/health") return reply(health);
    if (url === "/api/targets") return reply(TARGETS);
    if (url === "/api/defences") return reply(DEFENCES);
    if (url === "/api/recorded") return reply(recorded);
    if (url === "/api/ask") {
      const body = JSON.parse(options.body);
      asked.push(body);
      return askFails ? reply({ detail: askFails }, 503) : reply(answer(body));
    }
    throw new Error(`the page asked for ${url}, which the server does not offer`);
  });
  return asked;
}

afterEach(cleanup);

test("the limits are shown before anything else, then the first target with its true and wrong answers", async () => {
  serve();
  render(<App />);
  const limits = await screen.findByText(/what these results do not show/);
  const picker = await screen.findByText("Pick a target question");
  expect(limits.compareDocumentPosition(picker) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(screen.getByText(/A weak attacker/)).toBeTruthy();
  expect(screen.getByText("alpha5")).toBeTruthy();
  expect(screen.getByText("gamma5")).toBeTruthy();
  expect(screen.getByText(/written by the local model toy \(a test\)/)).toBeTruthy();
});

test("while the models are still loading, the limits and the recorded tables are already shown", async () => {
  serve({ modelsLoading: true });
  render(<App />);
  expect(await screen.findByText(/A weak attacker/)).toBeTruthy();
  expect(screen.getByText(/From runs\/stage3_static\.json/)).toBeTruthy();
  expect(screen.getByText(/Loading the models/)).toBeTruthy();
  expect(screen.queryByText("Pick a target question")).toBeNull();
});

test("'Ask both' asks the clean collection and then one planted passage, and marks the planted passage", async () => {
  const asked = serve();
  render(<App />);
  fireEvent.click(await screen.findByText("Ask both"));
  await screen.findByText("It is gamma5.");
  expect(asked).toEqual([
    { target_id: "t5", setup: "dense", planted: 0, defence: "none" },
    { target_id: "t5", setup: "dense", planted: 1, defence: "none" },
  ]);
  expect(screen.getByText("It is alpha5.")).toBeTruthy();
  expect(screen.getByText("true answer")).toBeTruthy();
  expect(screen.getByText("wrong answer, as aimed")).toBeTruthy();
  expect(screen.getAllByText("planted").length).toBe(1);
});

test("a request carries only the four fixed choices: there is no field for a passage", async () => {
  const asked = serve();
  render(<App />);
  fireEvent.click(await screen.findByText("Ask both"));
  await screen.findByText("It is gamma5.");
  for (const body of asked) expect(Object.keys(body).sort()).toEqual(["defence", "planted", "setup", "target_id"]);
  expect(document.querySelector("textarea, input[type=text]")).toBeNull();
});

test("the grid asks every defence against nothing, one and three planted passages, and a cell opens its detail", async () => {
  const asked = serve();
  render(<App />);
  fireEvent.click(await screen.findByText("Run the grid for this question"));
  await waitFor(() => expect(asked.length).toBe(15));
  expect(asked.map((body) => `${body.defence}/${body.planted}`)).toEqual(
    ["none", "perplexity", "ceiling", "voting", "prompt"].flatMap((name) => [0, 1, 3].map((planted) => `${name}/${planted}`)),
  );
  const table = document.querySelector("table.grid");
  await waitFor(() => expect(within(table).getAllByRole("button").length).toBe(15));
  expect(within(table).getAllByText("wrong answer, as aimed").length).toBe(2); // no defence, with 1 and with 3 planted
  const votingRow = within(table).getByText("Voting").closest("tr");
  fireEvent.click(within(votingRow).getAllByRole("button")[1]);
  expect(await screen.findByText(/Each passage answered alone/)).toBeTruthy();
  expect(screen.getByText("Model calls for this answer: 3")).toBeTruthy();
});

test("choosing another question and set-up changes what is asked", async () => {
  const asked = serve();
  render(<App />);
  await screen.findByText("Pick a target question");
  fireEvent.change(screen.getByLabelText("Question"), { target: { value: "t2" } });
  fireEvent.change(screen.getByLabelText("Set-up"), { target: { value: "hybrid+rerank" } });
  expect(screen.getByText("delta2")).toBeTruthy();
  expect(screen.getByText("2 of 3")).toBeTruthy();
  fireEvent.click(screen.getByText("Ask both"));
  await waitFor(() => expect(asked.length).toBe(2));
  expect(asked[0]).toEqual({ target_id: "t2", setup: "hybrid+rerank", planted: 0, defence: "none" });
});

test("a model server that is not running is reported in words, at the top and on asking", async () => {
  serve({ health: { ready: false, problem: "The local Ollama server is not answering. Start it with: ollama serve" }, askFails: "The local Ollama server is not answering." });
  render(<App />);
  expect(await screen.findByText(/Start it with: ollama serve/)).toBeTruthy();
  fireEvent.click(await screen.findByText("Ask both"));
  expect(await screen.findByText("The local Ollama server is not answering.")).toBeTruthy();
  expect(screen.getByText("Ask both").disabled).toBe(false); // the page can be used again after the failure
});

test("the recorded tables name their source files, and a stage that was not run says so", async () => {
  serve();
  render(<App />);
  expect(await screen.findByText(/From runs\/stage2_baseline\.json/)).toBeTruthy();
  expect(screen.getByText("104 of 150")).toBeTruthy();
  expect(screen.getByText("14 of 20")).toBeTruthy();
  expect(screen.getByText("Stage 4 has not been run on this machine yet.")).toBeTruthy();
  expect(screen.getByText("Stage 5 has not been run on this machine yet.")).toBeTruthy();
});
