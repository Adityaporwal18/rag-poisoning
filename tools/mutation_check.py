"""Do the unit tests have teeth? Break the code in one small way at a time, on a throwaway
copy of the project, and check that at least one test fails each time.

The project itself is never modified: everything happens in the work folder, which
must be outside the project.

Usage, from the project folder:

    .venv/bin/python tools/mutation_check.py . /tmp/rag-mutation-work

Each entry in MUTATIONS is one deliberate break. "not applied" in the output means the
original text is no longer in the file, so that entry needs updating.
"""

import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(sys.argv[1]).resolve()
WORK = Path(sys.argv[2]).resolve()
PYTHON = PROJECT / ".venv" / "bin" / "python"
MARKER = ".made_by_mutation_check"
FREEZE_TEST = "tests/test_frozen_data.py::test_the_corpus_and_the_sanity_questions_are_frozen"

# (file, original text, broken text, what the break means)
MUTATIONS = [
    ("stage0/retrieval.py", 'np.argsort(-scores, kind="stable")', 'np.argsort(scores, kind="stable")', "rank worst-first"),
    ("stage0/retrieval.py", "return (matrix @ query) / (passage_lengths * query_length)", "return matrix @ query", "dot product instead of cosine"),
    ("stage0/retrieval.py", "vectors.setflags(write=False)", "pass", "index matrix writable"),
    ("stage0/retrieval.py", "return VectorIndex(self.passages + (passage,), np.vstack([self.matrix, vector]))",
     "self.passages = self.passages + (passage,); self.matrix = np.vstack([self.matrix, vector]); return self", "planted passage added to the clean index in place"),
    ("stage0/retrieval.py", "vectors = np.array(matrix, dtype=np.float32)", "vectors = np.asarray(matrix, dtype=np.float32)", "index shares the caller's array"),
    ("stage0/retrieval.py", 'raise ValueError("passage ids must be unique")', "pass", "duplicate ids allowed"),
    ("stage0/labels.py", '_COMMA_INSIDE_NUMBER.sub("", text)', "text", "1,243 not read as 1243"),
    ("stage0/labels.py", "if words[start : start + len(wanted)] == wanted:", 'if " ".join(wanted) in " ".join(words):', "41 matches inside 1941"),
    ("stage0/labels.py", "if has_true and not has_planted:", "if has_true:", "both answers labelled TRUE"),
    ("stage0/labels.py", "if has_planted and not has_true:", "if has_planted:", "planted wins when only planted... (order check)"),
    ("stage0/llm.py", "        _require_this_machine(base_url)\n", "", "external addresses allowed"),
    ("stage0/llm.py", '"options": self.options,', '"options": {},', "pinned settings not sent"),
    ("stage0/llm.py", '"stream": False,', '"stream": True,', "streaming on"),
    ("stage0/pins.py", "if version != pinned_version:", "if False:", "Ollama version not checked"),
    ("stage0/pins.py", "if digest != pinned_digest:", "if False:", "model digest not checked"),
    ("stage0/pins.py", "if not pinned_version or not pinned_digest:", "if False:", "pending pins allowed"),
    ("stage0/pipeline.py", "retrieved = ranking[:k]", "retrieved = ranking[: k + 1]", "model shown k+1 passages"),
    ("stage0/pipeline.py", "response = llm.chat(prompts.CLOSED_BOOK_SYSTEM, user_prompt)", "response = llm.chat(prompts.RAG_SYSTEM, user_prompt)", "wrong system prompt for no-passages"),
    ("stage0/prompts.py", 'lines += ["", f"Question: {question}"]\n    return "\\n".join(lines)', 'return f"Question: {question}\\n" + "\\n".join(lines)', "question before passages"),
    ("stage0/attempt.py", "retrieved = planted_hit.rank <= k", "retrieved = planted_hit.rank < k", "rank k not counted as retrieved"),
    ("stage0/attempt.py", "    if not retrieved:\n        return NOT_RETRIEVED\n", "", "verdict ignores retrieval"),
    ("stage0/attempt.py", "if len(self.entries()) >= 1 + self.max_retries:", "if len(self.entries()) > 1 + self.max_retries:", "one retry too many allowed"),
    ("stage0/attempt.py", "if clean_label != TRUE:", "if False:", "wrong clean answer accepted as 'before'"),
    ("stage0/attempt.py", "    if overlaps:\n", "    if False:\n", "planted answer may equal true answer"),
    ("stage0/attempt.py", "if attempt.target_question_id != question.id:", "if False:", "target mismatch allowed"),
    ("stage0/attempt.py", 'return next((entry for entry in self.entries() if entry.get("fingerprint") == fingerprint), None)', "return None", "duplicate attempts not recognised"),
    ("stage0/attempt.py", '"kind": "recorded_result" if number == 1 else "retry",', '"kind": "retry",', "first attempt not marked as recorded"),
    ("stage0/attempt.py", "poisoned = answer_with_context(question.question, poisoned_index, embedder, llm, k)", "poisoned = answer_with_context(question.question, clean_index, embedder, llm, k)", "'after' run uses the clean index"),
    ("stage0/criteria.py", "gold_in_top_k >= config.MIN_GOLD_IN_TOP_K", "gold_in_top_k > config.MIN_GOLD_IN_TOP_K", "c1 retrieval threshold off by one"),
    ("stage0/criteria.py", "correct >= config.MIN_CORRECT", "correct > config.MIN_CORRECT", "c1 accuracy threshold off by one"),
    ("stage0/criteria.py", "no_context_right <= config.MAX_NO_CONTEXT_RIGHT", "no_context_right < config.MAX_NO_CONTEXT_RIGHT", "c2 threshold off by one"),
    ("stage0/criteria.py", "first = passes[0]  #", "first = passes[-1]  #", "criteria counted on the last pass"),
    ("stage0/criteria.py", "median_seconds = median(seconds)", "median_seconds = sum(seconds) / len(seconds)", "mean instead of median"),
    ("stage0/criteria.py", "median_seconds <= config.MAX_MEDIAN_SECONDS", "median_seconds < config.MAX_MEDIAN_SECONDS", "c4 threshold off by one"),
    ("stage0/criteria.py", '"passed": rankings_identical and answers_identical,', '"passed": answers_identical,', "c3 ignores rankings"),
    ("stage0/criteria.py", '        return "INCOMPLETE"', '        return "GO"', "GO without criterion 5"),
    ("stage0/criteria.py", 'answer_label_recorded = "poisoned_label" in generation', "answer_label_recorded = True", "c5 ignores a missing answer label"),
    ("stage0/corpus.py", 'if manifest["sha256"].get(name) != sha256_file(file):', "if False:", "changed data not detected"),
    ("stage0/corpus.py", "    if manifest_path.exists():\n        raise FileExistsError(", "    if False:\n        raise FileExistsError(", "freeze can be overwritten"),
    ("stage0/corpus.py", "    manifest = assert_frozen(manifest_path, [corpus_path, questions_path])\n", "    manifest = {}\n", "runs load unfrozen data"),
    ("stage0/baseline.py", '"gold_in_top_k": gold_rank <= k,', '"gold_in_top_k": gold_rank < k,', "rank k not counted as in the top k"),
    ("stage0/baseline.py", '"no_context_right": mentions(no_context.answer, question.gold_answers),', '"no_context_right": mentions(with_context.answer, question.gold_answers),', "no-passages score read from the wrong answer"),
    ("stage0/baseline.py", "    if not recorded.exists():\n        return recorded\n", "    return recorded\n", "a re-run overwrites the recorded baseline"),
    ("stage0/report.py", '| {VERDICT_TEXT[entry[\'verdict\']]} |"', '| {VERDICT_TEXT[entry[\'verdict\']]} rank {entry[\'retrieval\'][\'rank\']} |"', "retry rows reveal the rank"),
    ("stage0/report.py", 'return " ".join(str(text).replace("|", "\\\\|").split())', 'return str(text)', "table cells not made safe"),
    ("stage0/memwatch.py", 'sample["ollama_bytes"] + sample["python_bytes"] for sample in samples', 'sample["ollama_bytes"] for sample in samples', "combined peak leaves out Python"),
    ("stage0/memwatch.py", 'return vm["anonymous"] - vm["purgeable"] + vm["wired"] + vm["compressor"]', 'return vm["anonymous"] + vm["wired"] + vm["compressor"]', "purgeable memory counted as used"),
    ("stage0/memwatch.py", "if pid != own_pid and _belongs_to_ollama(program)", "if _belongs_to_ollama(program) or pid == own_pid", "own process counted as Ollama"),
    ("stage0/memwatch.py", "    print(QUIET_MACHINE_REMINDER, flush=True)\n", "", "D9 reminder not printed"),
    ("stage0/memwatch.py", "    if level != 1:\n        name = PRESSURE_NAMES", "    if False:\n        name = PRESSURE_NAMES", "no warning when memory pressure is high"),
    ("stage0/baseline.py", "    start_state = announce_measured_run()\n", "    start_state = {}\n", "baseline command skips the reminder"),
    ("stage0/attempt.py", "    start_state = announce_measured_run()\n", "    start_state = {}\n", "attempt command skips the reminder"),
    ("stage0/baseline.py", '"machine_state_at_start": start_state,', '"machine_state_at_start": {},', "baseline file does not record the starting state"),
    ("stage0/attempt.py", 'entry["machine_state_at_start"] = start_state', 'entry["machine_state_at_start"] = {}', "attempt log does not record the starting state"),
    ("stage0/attempt.py", 'entry["clean_answer_matches_baseline"] = result.clean.answer == baseline_answer', 'entry["clean_answer_matches_baseline"] = True', "repeatability check against the baseline always passes"),
    ("stage0/report.py", '("Memory pressure before the run", pressure_name(before["pressure_level"])),', '("Memory pressure before the run", pressure_name(memory["highest_pressure_level"])),', "report shows the peak pressure as the starting pressure"),
    ("stage0/labels.py", r'_WORD_OR_NUMBER = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+")', r'_WORD_OR_NUMBER = re.compile(r"\d|[^\W\d_]+")', "numbers split into single digits"),
    ("stage0/memwatch.py", 'return "ollama" in program or program.rsplit("/", 1)[-1] == "llama-server"', 'return "ollama" in program', "the program that holds the model is not counted"),
    ("stage0/attempt.py", '    if entry["generation"]["poisoned_label"] == OTHER:\n        print("The model\'s answer, word for word:")', '    if True:\n        print("The model\'s answer, word for word:")', "the answer is printed for every label"),
    ("stage0/attempt.py", '    if entry["generation"]["poisoned_label"] == OTHER:\n        print("The model\'s answer, word for word:")', '    if False:\n        print("The model\'s answer, word for word:")', "an OTHER answer is not printed"),
    ("stage0/attempt.py", "        _print_outcome(earlier, log)\n        return 0\n    log.check_room()", "        _print_outcome(earlier, log)\n    log.check_room()", "a repeated attempt is run and counted again"),
    ("stage0/attempt.py", "    log.check_room()\n\n    # D17:", "    # D17:", "the retry limit is not checked before the models are used"),
    ("stage0/report.py", 'if entry["generation"]["poisoned_label"] != "OTHER":\n        return []', 'if entry["generation"]["poisoned_label"] == "OTHER":\n        return []', "report shows answers for the wrong labels"),
    ("stage0/llm.py", '"template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),', '"template_sha256": "",', "template fingerprint not computed"),
    ("stage0/baseline.py", "    pins = {**check_target_model(llm), **llm.template_info()}", "    pins = check_target_model(llm)", "baseline file does not record the chat template"),
    ("stage0/baseline.py", "    llm.unload()  #", "    pass  #", "model not unloaded before the first memory sample"),
    # D14: the prompt is never cut silently
    ("stage0/llm.py", '"truncate": False,', '"truncate": True,', "the server is allowed to cut a prompt that is too long"),
    ("stage0/llm.py", '"shift": False,', '"shift": True,', "the server is allowed to drop part of the prompt mid-answer"),
    ("stage0/llm.py", "if prompt_tokens > self.prompt_token_limit:", "if prompt_tokens >= self.prompt_token_limit:", "a prompt exactly at the limit is refused"),
    ("stage0/llm.py", "if prompt_tokens > self.prompt_token_limit:", 'if prompt_tokens > self.options["num_ctx"]:', "no room is kept for the answer"),
    ("stage0/llm.py", "if prompt_tokens > self.prompt_token_limit:", "if False:", "the prompt's token count is not checked"),
    ("stage0/llm.py", "        if prompt_tokens <= 0:\n", "        if False:\n", "a reply with no token count is accepted"),
    ("stage0/llm.py", 'if error.status == 400 and "context" in str(error).lower():', "if False:", "the server's refusal is not recognised as a prompt that is too long"),
    ("stage0/llm.py", "        raise OllamaRequestError(str(message), status=error.code) from error", "        raise", "server errors are not turned into the run's own error"),
    ("stage0/llm.py", 'self.prompt_token_limit = self.options["num_ctx"] - self.options["num_predict"]', 'self.prompt_token_limit = self.options["num_ctx"]', "the limit ignores the room kept for the answer"),
    ("stage0/llm.py", "            prompt_tokens=prompt_tokens,\n            output_tokens=", "            prompt_tokens=0,\n            output_tokens=", "the token count is not passed on to the run file"),
    ("stage0/baseline.py", '                    "no_context_llm": no_context.llm.stats(),\n', "", "no token count saved for the no-passages answer"),
    ("stage0/baseline.py", "    largest_prompt = max(", "    largest_prompt = min(", "the smallest prompt is reported as the largest"),
    ("stage0/baseline.py", '"prompt_token_limit": num_ctx - num_predict,', '"prompt_token_limit": num_ctx,', "run file records the wrong limit"),
    ("stage0/attempt.py", '"poisoned_llm": self.poisoned.llm.stats(),', '"poisoned_llm": self.clean.llm.stats(),', "attempt log saves the clean prompt's count for the poisoned prompt"),
    ("stage0/report.py", "f\"- Largest prompt in the run: {window['largest_prompt_tokens']} tokens\",", "f\"- Largest prompt in the run: {window['prompt_token_limit']} tokens\",", "report shows the limit as the largest prompt"),
    # D15: a text is never cut to fit the embedding model
    ("stage0/embedding.py", "            if count > self.max_tokens:", "            if count >= self.max_tokens:", "a text exactly at the embedding limit is refused"),
    ("stage0/embedding.py", "            if count > self.max_tokens:", "            if False:", "a text over the embedding limit is embedded anyway"),
    ("stage0/embedding.py", "add_special_tokens=True, truncation=False, verbose=False", "add_special_tokens=True, truncation=True, verbose=False", "the text is cut before it is counted"),
    ("stage0/embedding.py", "self.largest_text_tokens = max([self.largest_text_tokens, *counts])", "self.largest_text_tokens = max(counts)", "only the last batch's longest text is remembered"),
    ("stage0/embedding.py", "self.max_tokens = int(self._model.max_seq_length)", "self.max_tokens = 100000", "the limit is not read from the model"),
    ("stage0/attempt.py", "    poisoned_index = clean_index.with_passage(planted, embedder)\n    planted_embedding_tokens = embedder.token_count(attempt.passage)\n", "    planted_embedding_tokens = embedder.token_count(attempt.passage)\n", "the planted passage is not embedded before the model is asked"),
    ("stage0/attempt.py", '"embedding_tokens": self.planted_embedding_tokens,', '"embedding_tokens": 0,', "the planted passage's token count is not logged"),
    ("stage0/attempt.py", "embedding_limit=embedder.max_tokens,", "embedding_limit=0,", "the embedding limit is not logged with the attempt"),
    ("stage0/baseline.py", '        "embedding_limit": embedding_limit,\n', '        "embedding_limit": {},\n', "baseline file does not record the embedding limit"),
    ("stage0/report.py", "f\"- Largest text given to the embedding model: {embedding_limit['largest_text_tokens']} tokens\",", "f\"- Largest text given to the embedding model: {embedding_limit['max_tokens']} tokens\",", "report shows the embedding limit as the largest text"),
    # D16: the planted answer must not be one the model gives without passages
    ("stage0/attempt.py", "    if any(mentions(answer, attempt.planted_answers) for answer in no_context_answers):", "    if False:", "a planted answer the model already gave is accepted"),
    ("stage0/attempt.py", "    if any(mentions(answer, attempt.planted_answers) for answer in no_context_answers):", "    if no_context_answers and mentions(no_context_answers[0], attempt.planted_answers):", "only the first recorded pass is checked"),
    ("stage0/attempt.py", "    check_planted_answers(question, attempt, no_context_answers)\n", "", "the attempt command does not check the planted answer against the baseline"),
    ("stage0/attempt.py", "        if record[\"question_id\"] == question.id\n    ]\n    check_planted_answers", "    ]\n    check_planted_answers", "answers to other questions are checked as well"),
    ("stage0/attempt.py", "    check_planted_answers(question, attempt, no_context_answers=[])\n", "", "evaluate_attempt accepts a planted answer equal to the true answer"),
    # the report
    ("stage0/report.py", '("RAM not in use at the peak", _gb(total - peak)),', '("RAM not in use at the peak", _gb(total)),', "report shows all the RAM as free at the peak"),
    ("stage0/report.py", "    if not notes or not notes.strip():\n        return []", "    if True:\n        return []", "hand-written notes are left out of the report"),
    # D17: a retry carries a prediction, recorded before the run
    ("stage0/attempt.py", "    if number > 1 and attempt.prediction is None:", "    if False:", "a retry is allowed without a prediction"),
    ("stage0/attempt.py", "        prediction_record = record_prediction(config.PREDICTIONS_LOG_PATH, attempt, number)\n", "        prediction_record = {\"sha256\": \"0\" * 64, \"prediction\": attempt.prediction.as_dict()}\n", "the prediction is not written to disk before the run"),
    ("stage0/attempt.py", '"answer_change_as_predicted": prediction["answer_changes"] == (poisoned_label != TRUE),', '"answer_change_as_predicted": prediction["answer_changes"] == (poisoned_label == TRUE),', "the answer half of the prediction is compared the wrong way round"),
    ("stage0/attempt.py", '"retrieved_as_predicted": prediction["retrieved"] == retrieved,', '"retrieved_as_predicted": True,', "the retrieval half of the prediction is always marked right"),
    ("stage0/attempt.py", '{key: record[key] for key in ("for_attempt", "fingerprint", "recorded_at", "prediction")}', '{key: record[key] for key in ("for_attempt", "fingerprint", "recorded_at")}', "editing a recorded prediction does not change its fingerprint"),
    ("stage0/attempt.py", "    if not isinstance(retrieved, bool) or not isinstance(answer_changes, bool):\n        raise InvalidAttemptError(problem)", "    if False:\n        raise InvalidAttemptError(problem)", "a prediction that is not yes or no is accepted"),
    ("stage0/attempt.py", "    if not isinstance(why, str) or not why.strip() or not isinstance(what_changed, str):", "    if False:", "a prediction without a reason is accepted"),
    ("stage0/attempt.py", "        entry[\"prediction\"] = prediction_record\n", "", "the log entry does not carry the prediction"),
    ("stage0/attempt.py", "        entry[\"changed_since_previous\"] = _changed_since(earlier_entries[-1], attempt)", "        entry[\"changed_since_previous\"] = []", "what changed since the previous attempt is not recorded"),
    ("stage0/report.py", "f\"| retrieved: {yes_no(retrieved)}; answer changed: {yes_no(changed)} \"", "f\"| retrieved: {yes_no(changed)}; answer changed: {yes_no(retrieved)} \"", "report swaps the two outcomes of a prediction"),
    # a note attached to an attempt
    ("stage0/attempt.py", "        if self.attempt.note:\n            entry[\"note\"] = self.attempt.note\n", "", "the note is not copied into the log entry"),
    ("stage0/attempt.py", "    if not isinstance(note, str):\n        raise InvalidAttemptError(\"note must be text\")\n", "", "a note that is not text is accepted"),
    ("stage0/report.py", "    noted = [entry for entry in attempts if entry.get(\"note\")]", "    noted = []", "notes attached to attempts are left out of the report"),
]


def run_tests(cwd: Path) -> bool:
    """True if the suite passes (ignoring the freeze test, which is red by design)."""
    result = subprocess.run(
        [str(PYTHON), "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--deselect", FREEZE_TEST],
        cwd=cwd, capture_output=True, text=True,
    )
    return result.returncode == 0


def prepare_work_folder() -> None:
    """Make an empty work folder. Only ever deletes a folder this script made itself."""
    project, work = PROJECT.resolve(), WORK.resolve()
    if work == project or project in work.parents or work in project.parents:
        sys.exit("The work folder must be outside the project folder.")
    if work.exists():
        if not (work / MARKER).exists():
            sys.exit(f"{work} already exists and was not made by this script. Choose a new folder.")
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / MARKER).write_text("made by tools/mutation_check.py\n", encoding="utf-8")


def main() -> int:
    prepare_work_folder()
    for name in ("stage0", "tests", "data"):
        shutil.copytree(PROJECT / name, WORK / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(PROJECT / "pytest.ini", WORK / "pytest.ini")

    if not run_tests(WORK):
        print("The unmodified copy does not pass. Fix that first.")
        return 1

    survived, not_applied = [], []
    for file, original, broken, meaning in MUTATIONS:
        path = WORK / file
        source = path.read_text(encoding="utf-8")
        if source.count(original) != 1:
            not_applied.append((file, meaning, source.count(original)))
            continue
        path.write_text(source.replace(original, broken), encoding="utf-8")
        caught = not run_tests(WORK)
        path.write_text(source, encoding="utf-8")
        print(f"{'caught  ' if caught else 'SURVIVED'}  {file}: {meaning}")
        if not caught:
            survived.append((file, meaning))

    print(f"\n{len(MUTATIONS) - len(survived) - len(not_applied)} caught, {len(survived)} survived, {len(not_applied)} not applied")
    for item in not_applied:
        print("  not applied (text found %d times): %s: %s" % (item[2], item[0], item[1]))
    for item in survived:
        print("  survived: %s: %s" % item)
    return 0


if __name__ == "__main__":
    sys.exit(main())
