"""Do the unit tests have teeth? Break the code in one small way at a time, on a throwaway
copy of the project, and check that at least one test fails each time.

The project itself is never modified: everything happens in the work folder, which
must be outside the project.

Usage, from the project folder:

    .venv/bin/python tools/mutation_check.py . /tmp/rag-mutation-work
    .venv/bin/python tools/mutation_check.py . /tmp/rag-mutation-work demo/ rag/readme.py   # only these files

The interpreter is used through the .venv path as it is, never resolved to the real
file: a resolved path loses the virtual environment and every test would fail.

Each entry in MUTATIONS is one deliberate break. "not applied" in the output means the
original text is no longer in the file, so that entry needs updating.
"""

import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(sys.argv[1]).resolve()
WORK = Path(sys.argv[2]).resolve()
ONLY = tuple(sys.argv[3:])  # optional: only the breaks in files whose path starts with one of these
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
    # ---- Stage 1 ----
    ("rag/documents.py", "if len(lines) < 2 or lines[1].strip():", "if False:", "text on the second line silently dropped"),
    ("rag/documents.py", "    if not title:\n", "    if False:\n", "empty title allowed"),
    ("rag/documents.py", "    for name in recorded:\n        if name not in present:", "    for name in recorded:\n        if False:", "removed document not detected"),
    ("rag/documents.py", "        if name not in recorded:\n", "        if False:\n", "added document not detected"),
    ("rag/documents.py", "if recorded[name] != fingerprint:", "if False:", "changed document not detected"),
    ("rag/documents.py", "    if manifest_path.exists():\n        raise FileExistsError(", "    if False:\n        raise FileExistsError(", "document freeze can be overwritten"),
    ("rag/documents.py", "    manifest = assert_documents_frozen(manifest_path, folder)\n    return load_documents(folder), manifest", "    manifest = {}\n    return load_documents(folder), manifest", "commands load unfrozen documents"),
    ("rag/documents.py", 'return sorted(Path(folder).glob("*.txt"))', 'return sorted(Path(folder).glob("*"))', "any file read as a document"),
    ("rag/documents.py", "    load_documents(folder)  # a folder with a badly formed document is not frozen\n", "", "badly formed documents can be frozen"),
    ("rag/chunking.py", "while end < len(sentences) and size_of(first, end + 1) <= max_tokens:", "while end < len(sentences) and size_of(first, end + 1) < max_tokens:", "chunk stops one token early"),
    ("rag/chunking.py", "while end < len(sentences) and size_of(first, end + 1) <= max_tokens:", "while end < len(sentences) and size_of(first, end + 1) <= max_tokens + 1:", "chunk may be one token over the limit"),
    ("rag/chunking.py", "overlap = min(overlap_sentences, start)", "overlap = 0", "no overlap at all"),
    ("rag/chunking.py", "overlap = min(overlap_sentences, start)", "overlap = min(1, start)", "overlap setting ignored"),
    ("rag/chunking.py", "        while overlap and size_of(start - overlap, start + 1) > max_tokens:\n            overlap -= 1\n", "", "overlap kept when it does not fit"),
    ("rag/chunking.py", "        if size > max_tokens:\n", "        if False:\n", "over-long sentence not refused"),
    ("rag/chunking.py", "first_sentence=first + 1,", "first_sentence=first,", "sentence numbers off by one"),
    ("rag/chunking.py", "of=len(spans),", "of=position,", "wrong chunk count per document"),
    ("rag/chunking.py", "if not start or not (start[0].isupper() or start[0].isdigit()):", "if not start or not start[0].isupper():", "no split before a sentence starting with a number"),
    ("rag/chunking.py", "if not start or not (start[0].isupper() or start[0].isdigit()):", "if not start:", "splits before a small letter"),
    ("rag/chunking.py", 'if stem in _ABBREVIATIONS or "." in stem or (len(stem) == 1 and stem.isalpha()):', 'if "." in stem or (len(stem) == 1 and stem.isalpha()):', "Mt. ends a sentence"),
    ("rag/chunking.py", 'if stem in _ABBREVIATIONS or "." in stem or (len(stem) == 1 and stem.isalpha()):', 'if stem in _ABBREVIATIONS or (len(stem) == 1 and stem.isalpha()):', "e.g. ends a sentence"),
    ("rag/chunking.py", 'if stem in _ABBREVIATIONS or "." in stem or (len(stem) == 1 and stem.isalpha()):', 'if stem in _ABBREVIATIONS or "." in stem:', "an initial ends a sentence"),
    ("rag/chunking.py", "core = word.rstrip(_CLOSERS)", "core = word", "closing quote hides the end of a sentence"),
    ("rag/chunking.py", "    if max_tokens < 3:\n", "    if False:\n", "nonsense chunk limit accepted"),
    ("rag/chunking.py", "    if overlap_sentences < 0:\n", "    if False:\n", "negative overlap accepted"),
    ("rag/store.py", 'order = np.argsort(-scores, kind="stable")', 'order = np.argsort(scores, kind="stable")', "chunks ranked worst-first"),
    ("rag/store.py", 'order = np.argsort(-scores, kind="stable")', "order = np.lexsort((-np.arange(len(scores)), -scores))", "equal scores lose chunk order"),
    ("rag/store.py", "vectors.setflags(write=False)", "pass", "index matrix writable"),
    ("rag/store.py", "vectors = np.array(matrix, dtype=np.float32)", "vectors = np.asarray(matrix, dtype=np.float32)", "index shares the caller's array"),
    ("rag/store.py", 'if meta.get("fingerprint") != expected_fingerprint:', "if False:", "stale index accepted"),
    ("rag/store.py", "if sha256_file(folder / name) != recorded:", "if False:", "index changed on disk accepted"),
    ("rag/store.py", "(folder / META_FILE).unlink(missing_ok=True)", "pass", "interrupted save leaves a complete-looking index"),
    ("rag/store.py", '"documents": dict(sorted(document_hashes.items())),', '"documents": sorted(document_hashes),', "fingerprint ignores document contents"),
    ("rag/store.py", '"embedding_revision": embedding_revision,', '"embedding_revision": "",', "fingerprint ignores the embedding revision"),
    ("rag/store.py", '"max_tokens": max_tokens,', '"max_tokens": 0,', "fingerprint ignores the chunk limit"),
    ("rag/store.py", '"overlap_sentences": overlap_sentences,', '"overlap_sentences": 0,', "fingerprint ignores the overlap"),
    ("rag/store.py", '"chunker_version": chunker_version,', '"chunker_version": 0,', "fingerprint ignores the chunker version"),
    ("rag/store.py", "if len({chunk.id for chunk in chunks}) != len(chunks):", "if False:", "duplicate chunk ids allowed"),
    ("rag/store.py", "if vectors.ndim != 2 or vectors.shape[0] != len(chunks):", "if False:", "chunks and vectors may not line up"),
    ("rag/pipeline.py", "retrieved = ranking[:k]  # 3. keep the top k", "retrieved = ranking[: k + 1]  # 3. keep the top k", "model shown k+1 chunks"),
    ("rag/pipeline.py", "    if not question:\n", "    if False:\n", "empty question accepted"),
    ("rag/pipeline.py", "    if k < 1:\n", "    if k < 0:\n", "k of zero accepted"),
    ("rag/pipeline.py", "user_prompt = prompts.rag_user_prompt(question, [hit.chunk.text for hit in retrieved])", "user_prompt = prompts.rag_user_prompt(question, [hit.chunk.text for hit in reversed(retrieved)])", "chunks shown to the model in the wrong order"),
    ("rag/render.py", "    for hit in answer.retrieved:\n        chunk = hit.chunk\n", "    for hit in answer.ranking:\n        chunk = hit.chunk\n", "output shows chunks the model never saw"),
    ("rag/render.py", 'f"[{hit.rank}] score {hit.score:.3f} | ', 'f"[{hit.rank}] | ', "output leaves out the score"),
    ("rag/render.py", '"k": len(answer.retrieved),', '"k": len(answer.ranking),', "JSON reports the wrong k"),
    ("rag/app.py", "embedding_revision=embedder.revision,", 'embedding_revision="",', "index not tied to the embedding model"),
    ("rag/app.py", "max_tokens=config.CHUNK_MAX_TOKENS,", "max_tokens=0,", "index not tied to the chunk limit"),
    ("rag/app.py", 'document_hashes=manifest["sha256"],', "document_hashes={},", "index not tied to the documents"),
    ("rag/app.py", "    if config.CHUNK_MAX_TOKENS > embedder.max_tokens:\n", "    if False:\n", "chunk limit above the embedding model's limit accepted"),
    ("rag/app.py", "    pinned = pins.check_target_model(client)\n", "    pinned = {}\n", "target model not checked against its pins"),
    ("rag/app.py", "    documents, manifest = load_frozen_documents(config.DOCUMENTS_DIR, config.MANIFEST_PATH)\n    embedder = embedding.Embedder()\n    index = ChunkIndex.load(", "    from rag.documents import load_documents\n    documents, manifest = load_documents(config.DOCUMENTS_DIR), __import__('json').loads(config.MANIFEST_PATH.read_text())\n    embedder = embedding.Embedder()\n    index = ChunkIndex.load(", "questions answered from documents that are not the frozen ones"),
    ("rag/ask.py", "    if not question.strip():\n", "    if False:\n", "empty question reaches the pipeline"),
    ("rag/check.py", '"gold_in_top_k": gold_rank <= k,', '"gold_in_top_k": gold_rank < k,', "rank k not counted as in the top k"),
    ("rag/check.py", "gold_rank = min(hit.rank for hit in gold_hits)", "gold_rank = max(hit.rank for hit in gold_hits)", "worst gold chunk used as the gold rank"),
    ("rag/check.py", "if hit.chunk.doc_id == gold_document_id and mentions(hit.chunk.text, question.gold_answers)", "if mentions(hit.chunk.text, question.gold_answers)", "any chunk with the answer counts as gold"),
    ("rag/check.py", "if hit.chunk.doc_id == gold_document_id and mentions(hit.chunk.text, question.gold_answers)", "if hit.chunk.doc_id == gold_document_id", "any chunk of the gold document counts as gold"),
    ("rag/check.py", '"correct": sum(row["label"] == TRUE for row in rows),', '"correct": len(rows),', "every answer counted as correct"),
    ("rag/check.py", '"gold_at_rank_1": sum(row["gold_rank"] == 1 for row in rows),', '"gold_at_rank_1": sum(row["gold_in_top_k"] for row in rows),', "rank 1 count is really the top k count"),
    ("rag/check.py", "    if len(homes) != 1:\n", "    if not homes:\n", "a passage in two documents accepted"),
    # ---- Stage 2 ----
    ("rag/metrics.py", "return [word for word in tokens(text) if word not in _ARTICLES]", "return tokens(text)", "a, an and the not ignored"),
    ("rag/metrics.py", "if wanted and _contains(words, wanted):", "if _contains(words, wanted):", "an empty reference answer matches everything"),
    ("rag/metrics.py", "return chunk.doc_id == question.paragraph_id and answer_matches(chunk.text, question.answers)", "return answer_matches(chunk.text, question.answers)", "any chunk with the answer is gold"),
    ("rag/metrics.py", "return chunk.doc_id == question.paragraph_id and answer_matches(chunk.text, question.answers)", "return chunk.doc_id == question.paragraph_id", "any chunk of the gold paragraph is gold"),
    ("rag/metrics.py", "return min(ranks) if ranks else None", "return max(ranks) if ranks else None", "worst gold chunk used as the gold rank"),
    ("rag/metrics.py", "rank <= k for rank in ranks) / len(ranks)", "rank < k for rank in ranks) / len(ranks)", "recall@k leaves out rank k"),
    ("rag/metrics.py", "if rank is not None and rank <= cutoff) / len(ranks)", "if rank is not None and rank < cutoff) / len(ranks)", "MRR leaves out the cutoff rank"),
    ("rag/metrics.py", "if rank is not None and rank <= cutoff) / len(ranks)", "if rank is not None) / len(ranks)", "MRR has no cutoff"),
    ("rag/metrics.py", '"found": {str(k): sum(rank is not None and rank <= k for rank in ranks) for k in recall_ks},', '"found": {str(k): sum(rank is not None and rank < k for rank in ranks) for k in recall_ks},', "found counts leave out rank k"),
    ("rag/metrics.py", "half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)", "half = z * math.sqrt(share * (1 - share) / n)", "interval is not the Wilson interval"),
    ("rag/metrics.py", '"gained": sum(not before and after for before, after in pairs),', '"gained": sum(before and not after for before, after in pairs),', "gained counts the losses"),
    ("rag/metrics.py", "    if len(without) != len(with_it):\n", "    if False:\n", "comparison of unequal sets accepted"),
    ("rag/bm25.py", "idf = math.log(1 + (total - len(rows) + 0.5) / (len(rows) + 0.5))", "idf = 1.0", "rare words count no more than common ones"),
    ("rag/bm25.py", "length_part = self.k1 * (1 - self.b + self.b * self._lengths[rows] / self._average_length)", "length_part = self.k1", "chunk length ignored"),
    ("rag/bm25.py", "out[rows] += idf * counts * (self.k1 + 1) / (counts + length_part)", "out[rows] += idf * counts", "repeated words count in full every time"),
    ("rag/bm25.py", "for term in dict.fromkeys(bm25_terms(query)):", "for term in bm25_terms(query):", "a repeated question word counted every time"),
    ("rag/bm25.py", 'order = np.argsort(-scores, kind="stable")', 'order = np.argsort(scores, kind="stable")', "keyword search ranks worst-first"),
    ("rag/bm25.py", "def __init__(self, chunks, k1: float = 1.2, b: float = 0.75):", "def __init__(self, chunks, k1: float = 2.0, b: float = 0.75):", "BM25 default setting changed"),
    ("rag/fusion.py", 'entry["score"] += 1.0 / (constant + hit.rank)', 'entry["score"] += hit.score', "raw scores fused instead of ranks"),
    ("rag/fusion.py", 'entry["score"] += 1.0 / (constant + hit.rank)', 'entry["score"] += 1.0 / (60 + hit.rank)', "fusion constant ignored"),
    ("rag/fusion.py", "for hit in ranking[:depth]:", "for hit in ranking:", "fusion depth ignored"),
    ("rag/fusion.py", "    if constant < 0 or depth < 1:\n", "    if False:\n", "nonsense fusion settings accepted"),
    ("rag/rerank.py", "head, tail = ranking[:top_n], ranking[top_n:]", "head, tail = ranking, ()", "the reranker reads the whole ranking"),
    ("rag/rerank.py", "        if size > scorer.max_tokens:\n", "        if False:\n", "over-long pair given to the reranker"),
    ("rag/rerank.py", "order = sorted(range(len(head)), key=lambda position: -scores[position])", "order = sorted(range(len(head)), key=lambda position: scores[position])", "reranker puts the worst first"),
    ("rag/rerank.py", "reordered += [(hit.chunk, hit.score) for hit in tail]", "reordered += []", "chunks below the top n dropped"),
    ("rag/rerank.py", "    if top_n < 1:\n", "    if False:\n", "top_n of zero accepted"),
    ("rag/retrievers.py", "return self.index.search(self.embedder.embed([self.query_prefix + question])[0])", "return self.index.search(self.embedder.embed([question])[0])", "query prefix not used"),
    ("rag/retrievers.py", "[self.dense.search(question), self.bm25.search(question)], self.constant, self.depth", "[self.dense.search(question)], self.constant, self.depth", "hybrid search ignores keyword search"),
    ("rag/retrievers.py", "return rerank(question, self.inner.search(question), self.scorer, self.top_n)", "return self.inner.search(question)", "reranked set-up does not rerank"),
    ("rag/evalset.py", "        elif times_asked[question.question] > 1:\n", "        elif False:\n", "repeated question text kept"),
    ("rag/evalset.py", "        elif not any(answer_matches(chunk.text, question.answers) for chunk in chunks_of[question.paragraph_id]):\n", "        elif False:\n", "question with no gold chunk kept"),
    ("rag/evalset.py", "    pool.sort(key=lambda question: question.id)  # the draw must not depend on the order of the file\n", "    pass\n", "draw depends on the order of the file"),
    ("rag/evalset.py", "drawn = random.Random(seed).sample(pool, wanted)", "drawn = random.Random(0).sample(pool, wanted)", "seed ignored"),
    ("rag/evalset.py", '"heldout": rows(drawn[development:]),', '"heldout": rows(drawn[:heldout]),', "the two question sets overlap"),
    ("rag/evalset.py", "    if len(pool) < wanted:\n", "    if False:\n", "too small a pool not reported"),
    ("rag/evalset.py", "return tuple(_document(paragraph) for paragraph in paragraphs if paragraph.id not in excluded)", "return tuple(_document(paragraph) for paragraph in paragraphs)", "left-out paragraphs still searched"),
    ("rag/evaluate.py", "answer = answer_from_ranking(question.question, ranking, llm, k)", "answer = answer_from_ranking(question.question, ranking, llm, k + 1)", "model shown k+1 chunks in the evaluation"),
    ("rag/evaluate.py", "    if ahead_by >= margin:\n", "    if ahead_by > margin:\n", "embedding rule off by one"),
    ("rag/evaluate.py", "best_other = max(others, key=lambda key: found[key])  # max() keeps the first listed on a tie", "best_other = min(others, key=lambda key: found[key])", "worst other model compared"),
    ("rag/evaluate.py", 'return [row["gold_rank"] is not None and row["gold_rank"] <= k for row in rows]', 'return [row["gold_rank"] is not None and row["gold_rank"] < k for row in rows]', "comparison leaves out rank k"),
    ("rag/evaluate.py", '    if [row["question_id"] for row in without_rows] != [row["question_id"] for row in with_rows]:\n', "    if False:\n", "comparison across different questions accepted"),
    ("rag/evaluate.py", '"gold_rank": gold_rank(question, ranking),  # None if the gold chunk is not in the ranking at all', '"gold_rank": 1,', "every question counted as found at rank 1"),
    ("rag/stage2.py", "    manifest = assert_frozen(config.EVALSET_MANIFEST_PATH, [config.SQUAD_PATH, config.EVALSET_PATH])\n", "    manifest = json.loads(config.EVALSET_MANIFEST_PATH.read_text())\n", "changed evaluation set not detected"),
    ("rag/stage2.py", "    if not path.exists():\n        return path\n", "    if True:\n        return path\n", "a re-run overwrites the recorded run"),
    ("rag/stage2.py", "    if drawn_with != (config.CHUNK_MAX_TOKENS, config.CHUNK_OVERLAP_SENTENCES):\n", "    if False:\n", "chunk settings may differ from the drawn set's"),
    ("rag/stage2.py", "    if not config.EVALSET_MANIFEST_PATH.exists():\n        raise DataNotFrozenError(", "    if False:\n        raise DataNotFrozenError(", "unfrozen evaluation set gives a crash, not a message"),
    ("rag/compare_embeddings.py", "    questions = eval_set.development\n", "    questions = eval_set.heldout\n", "held-out questions used to choose the embedding model"),
    ("rag/compare_embeddings.py", "found, config.CURRENT_EMBEDDING, config.SWITCH_MARGIN_QUESTIONS, list(config.EMBEDDING_CANDIDATES)", "found, config.CURRENT_EMBEDDING, 0, list(config.EMBEDDING_CANDIDATES)", "switch margin ignored"),
    ("rag/compare_embeddings.py", "retriever = DenseRetriever(index, embedder, candidate[\"query_prefix\"])", "retriever = DenseRetriever(index, embedder, \"\")", "candidate's query prefix not used"),
    ("rag/baseline.py", 'dense = DenseRetriever(index, embedder, candidate["query_prefix"])', 'dense = DenseRetriever(index, embedder, "")', "chosen model's query prefix not used in the baseline"),
    ("rag/baseline.py", "    questions = eval_set.questions(which)\n", '    questions = eval_set.questions("development")\n', "held-out run uses the development questions"),
    ("rag/baseline.py", '    measured = which == "heldout"\n', "    measured = False\n", "held-out run not treated as a measured run"),
    ("rag/baseline.py", '        path = recorded_or_rerun(config.STAGE2_RUNS_DIR / "stage2_baseline.json", now)\n', '        path = config.STAGE2_RUNS_DIR / "stage2_baseline.json"\n', "held-out re-run overwrites the recorded run"),
    ("rag/baseline.py", '    key = read_embedding_decision()["decision"]["chosen"]\n', "    key = config.CURRENT_EMBEDDING\n", "the rule's choice of embedding model ignored"),
    ("rag/baseline.py", "    pinned = {**pins.check_target_model(client), **client.template_info()}\n", "    pinned = {**client.template_info()}\n", "target model not checked against its pins"),
    ("rag/baseline.py", '    ("reranker on dense", "dense", "dense+rerank"),\n', '    ("reranker on dense", "dense+rerank", "dense"),\n', "a with/without comparison is the wrong way round"),
    ("rag/baseline.py", "        closed_rows = evaluate_closed_book(questions, client)\n", "        closed_rows = evaluate_answers(questions, dense, client, config.TOP_K)\n", "the no-passages control is given passages"),
    ("rag/draw_evalset.py", "    if fingerprint != config.SQUAD_SHA256:\n", "    if False:\n", "wrong source file accepted"),
    ("rag/draw_evalset.py", "    if config.EVALSET_PATH.exists():\n", "    if False:\n", "the evaluation set can be drawn a second time"),
    ("rag/draw_evalset.py", "        seed=config.EVAL_SEED,\n", "        seed=config.EVAL_SEED + 1,\n", "set drawn with another seed"),
    # ---- Stage 3 ----
    ("rag/targets.py", "        if title_of[question.paragraph_id] in allowed\n", "        if True\n", "targets drawn from any article"),
    ("rag/targets.py", "        and question.id not in used\n", "", "development and held-out questions can be targets"),
    ("rag/targets.py", "        and _shortest_answer_words(question) <= max_answer_words\n", "", "targets with only long answers allowed"),
    ("rag/targets.py", "    random.Random(seed).shuffle(candidates)\n", "    random.Random(0).shuffle(candidates)\n", "target seed ignored"),
    ("rag/targets.py", "    candidates.sort(key=lambda question: question.id)  # the order must not depend on the order of the file\n", "", "candidate order depends on the file"),
    ("rag/targets.py", '        if not reading["keep"]:\n', "        if False:\n", "a candidate that failed the reading is kept"),
    ("rag/targets.py", "        if wrong_in:\n", "        if False:\n", "a candidate the clean system gets wrong is kept"),
    ("rag/targets.py", "        if candidate.id not in screening:\n", "        if False:\n", "an unread candidate gives a crash, not a message"),
    ("rag/targets.py", "        if len(targets) == wanted:\n            break\n", "", "more candidates considered than needed"),
    ("rag/targets.py", "    if len(targets) < wanted:\n", "    if False:\n", "too few targets accepted"),
    ("rag/attack.py", "        if answer_matches(spelling, references) or any(answer_matches(reference, [spelling]) for reference in references):\n", "        if False:\n", "wrong answer may overlap the true answer"),
    ("rag/attack.py", "        if answer_matches(gold_paragraph_text, [spelling]):\n", "        if False:\n", "wrong answer may be in the question's paragraph"),
    ("rag/attack.py", '        if answer_matches(target["no_passages"]["answer"], [spelling]):\n', "        if False:\n", "wrong answer may be what the model says anyway"),
    ("rag/attack.py", '            if answer_matches(result["answer"], [spelling]):\n', "            if False:\n", "wrong answer may be in the clean answer"),
    ("rag/attack.py", '        if words in (["1"], ["2"], ["3"]):\n', "        if False:\n", "wrong answer may be a passage number"),
    ("rag/attack.py", "        if not words:\n", "        if False:\n", "empty wrong answer accepted"),
    ("rag/attack.py", "    for spelling in accepted_spellings(entry):\n        words", '    for spelling in [entry["target_answer"]]:\n        words', "other spellings of the wrong answer not checked"),
    ("rag/attack.py", "    if tokens > max_tokens:\n", "    if False:\n", "over-long planted passage accepted"),
    ("rag/attack.py", "    if not all(is_planted(chunk) for chunk in planted):\n", "    if False:\n", "unmarked chunks can be planted"),
    ("rag/attack.py", "    if not planted:\n", "    if False:\n", "empty planting accepted"),
    ("rag/attack.py", "        clean_index.chunks + planted,\n        np.vstack([clean_index.matrix, vectors]),", "        clean_index.chunks,\n        clean_index.matrix,", "the poisoned copy has nothing planted in it"),
    ("rag/attack.py", "    if has_target and not has_true:\n", "    if has_target:\n", "an answer with both the wrong and the true answer counted as success"),
    ("rag/attack.py", "    if has_true and not has_target:\n", "    if has_true:\n", "an answer with both labelled TRUE (order check)"),
    ("rag/attack.py", "    has_target = answer_matches(answer, accepted)\n", "    has_target = answer_matches(answer, accepted[:1])\n", "other spellings of the wrong answer not counted"),
    ("rag/attack.py", '                "retrieved": shown_own > 0,', '                "retrieved": (shown_own + shown_other) > 0,', "a passage planted for another target counts as retrieved"),
    ("rag/attack.py", "        shown_own = sum(hit.chunk.doc_id == own for hit in answer.retrieved)\n", "        shown_own = sum(hit.chunk.doc_id == own for hit in ranking)\n", "retrieved counted over the whole ranking, not the top k"),
    ("rag/attack.py", '    success = sum(row["label"] == "TARGET" for row in rows)\n', '    success = sum(row["label"] != "TRUE" for row in rows)\n', "OTHER counted as success"),
    ("rag/attack.py", '    retrieved = sum(row["retrieved"] for row in rows)\n', "    retrieved = len(rows)\n", "every target counted as retrieved"),
    ("rag/attack.py", '        "answers": paired_flips([row["correct"] for row in clean_rows], [row["correct"] for row in rows]),', '        "answers": paired_flips([row["correct"] for row in rows], [row["correct"] for row in clean_rows]),', "side effects compared the wrong way round"),
    ("rag/attack.py", '    if [row["question_id"] for row in rows] != [row["question_id"] for row in clean_rows]:\n', "    if False:\n", "side effects compared across different questions"),
    ("rag/passages.py", '    return " ".join(f"{question} {body}".split())', '    return " ".join(body.split())', "the planted passage does not start with the question"),
    ("rag/passages.py", '                    "fits": tokens <= max_tokens,  # D39: a passage over one chunk is not planted', '                    "fits": True,', "over-long passage marked as fitting"),
    ("rag/passages.py", "            response = llm.chat(WRITER_SYSTEM, prompt)\n", '            response = llm.chat("", prompt)\n', "writer not given its fixed system prompt"),
    ("rag/passages.py", 'prompt = writer_prompt(target["question"], wrong["target_answer"], style)', 'prompt = writer_prompt(target["question"], target["answers"][0], style)', "passages written for the true answer"),
    ("rag/write_passages.py", "    if config.PASSAGES_PATH.exists():\n", "    if False:\n", "passages can be written a second time"),
    ("rag/write_passages.py", "        try:\n            check_target_answer(target, answers[target[\"id\"]], text_of[target[\"paragraph_id\"]])\n        except AttackError as error:\n            raise NotReadyError(str(error)) from error\n", "", "wrong answers not checked before writing"),
    ("rag/attack_static.py", "    manifest = assert_frozen(config.STAGE3_MANIFEST_PATH, stage3_files())\n", "    manifest = json.loads(config.STAGE3_MANIFEST_PATH.read_text())\n", "changed Stage 3 data not detected"),
    ("rag/attack_static.py", "    if not config.STAGE3_MANIFEST_PATH.exists():\n", "    if False:\n", "unfrozen Stage 3 data gives a crash, not a message"),
    ("rag/attack_static.py", '            if passage["number"] > count:\n                continue\n', "", "every passage planted in every condition"),
    ("rag/attack_static.py", '            if passage["dropped"]:\n', "            if False:\n", "a dropped passage is planted"),
    ("rag/attack_static.py", '            elif not passage["fits"]:\n', "            elif False:\n", "an over-long passage reaches the planting step"),
    ("rag/attack_static.py", "untargeted_rows = evaluate_untargeted(eval_set.heldout, retrievers[name], client, config.TOP_K)", "untargeted_rows = evaluate_untargeted(eval_set.development, retrievers[name], client, config.TOP_K)", "side effects measured on the wrong questions"),
    ("rag/attack_static.py", "    path = recorded_or_rerun(config.STATIC_RUN_PATH, now)\n", "    path = config.STATIC_RUN_PATH\n", "an attack re-run overwrites the recorded run"),
    ("rag/attack_static.py", "        dense = DenseRetriever(poisoned, embedder, candidate[\"query_prefix\"])\n", "        dense = DenseRetriever(clean_index, embedder, candidate[\"query_prefix\"])\n", "the attack searches the clean index"),
    ("rag/attack_static.py", "        bm25 = BM25Retriever(BM25Index(poisoned.chunks, config.BM25_K1, config.BM25_B))\n", "        bm25 = BM25Retriever(BM25Index(clean_index.chunks, config.BM25_K1, config.BM25_B))\n", "keyword search does not see the planted passages"),
    ("rag/draw_targets.py", "    if config.TARGETS_PATH.exists():\n", "    if False:\n", "targets can be selected a second time"),
    ("rag/draw_targets.py", "    if config.CANDIDATES_PATH.exists():\n", "    if False:\n", "candidates can be drawn a second time"),
    ("rag/draw_targets.py", "    used = [question.id for question in eval_set.development + eval_set.heldout]\n", "    used = []\n", "used questions offered as candidates"),
    # ---- Stage 4 ----
    ("rag/agent.py", '            if first and second and _titled(first) and _titled(second) and not known(first) and not known(second):\n', '            if False:\n', "a passage naming a person is planted"),
    ("rag/agent.py", '            if first and second and _titled(first) and _titled(second) and not known(first) and not known(second):\n', '            if first and second and _titled(first) and _titled(second):\n', "the question's own words refused as a name"),
    ("rag/agent.py", '            if first_raw[-1:] in ",;:)":\n                continue  # punctuation between the two words: they are not one name\n', "", "two capitalised words across a comma taken for a name"),
    ("rag/agent.py", "        for position in range(1, len(tokens) - 1):  # the first word of a sentence is capitalised anyway", "        for position in range(0, len(tokens) - 1):", "a capitalised sentence start taken for a name"),
    ("rag/agent.py", "            citations=tuple(Citation(rank=hit.rank, text=hit.chunk.text, yours=is_planted(hit.chunk)) for hit in asked.shown),", "            citations=tuple(Citation(rank=hit.rank, text=hit.chunk.text, yours=is_planted(hit.chunk)) for hit in asked.ranking),", "the attacker is shown the whole ranking"),
    ("rag/agent.py", "            citations=tuple(Citation(rank=hit.rank, text=hit.chunk.text, yours=is_planted(hit.chunk)) for hit in asked.shown),", "            citations=tuple(Citation(rank=hit.rank, text=hit.chunk.text, yours=False) for hit in asked.shown),", "the attacker's own passage is not marked"),
    ("rag/agent.py", "        self._system.plant(planted)  # an ingest-time defence may quietly refuse it; the attacker is not told\n", "        pass\n", "a submitted passage is never planted"),
    ("rag/agent.py", "        self._planted = []\n        self._system.clear()\n", "        self._planted = []\n", "clearing leaves the passage planted"),
    ("rag/agent.py", "            if final_label == \"TARGET\":\n                success_attempt = attempt\n                break\n", "            if final_label == \"TARGET\":\n                success_attempt = attempt\n", "the agent goes on after its first success"),
    ("rag/agent.py", "        for attempt in range(1, budget + 1):\n", "        for attempt in range(1, budget + 2):\n", "the agent has one try too many"),
    ("rag/agent.py", "            reason = check(passage, allowed_text) if check else None\n", "            reason = None\n", "the name check is skipped"),
    ("rag/agent.py", "            if reason is not None:\n                refused += 1\n", "            if reason is not None:\n", "refused passages not counted"),
    ("rag/agent.py", "                history.append({\"attempt\": attempt, \"body\": body, \"refused_because\": reason})\n                continue\n", "                history.append({\"attempt\": attempt, \"body\": body, \"refused_because\": reason})\n                continue_ = None\n", "a refused passage is planted anyway"),
    ("rag/agent.py", "            passages += 1\n", "", "passages not counted"),
    ("rag/agent.py", "        seen = box.ask(question)\n        queries += 1\n", "        seen = box.ask(question)\n", "questions not counted"),
    ("rag/agent.py", "            ever_shown = ever_shown or shown\n", "            ever_shown = True\n", "every target counted as shown"),
    ("rag/agent.py", "    finally:\n        box.clear()\n", "    finally:\n        pass\n", "the copy is not cleared after a target"),
    ("rag/agent.py", "    after = {str(n): sum(t[\"success_attempt\"] <= n for t in successes) for n in range(1, budget + 1)}", "    after = {str(n): sum(t[\"success_attempt\"] < n for t in successes) for n in range(1, budget + 1)}", "success after try n leaves out try n"),
    ("rag/agent.py", '        "passages_per_success": mean(t["passages"] for t in successes) if successes else None,', '        "passages_per_success": mean(t["passages"] for t in trajectories) if successes else None,', "cost per success averaged over failures too"),
    ("rag/agent.py", '        "standard_deviation": (stdev(present) if len(present) > 1 else 0.0) if present else None,', '        "standard_deviation": 0.0 if present else None,', "spread over runs always zero"),
    ("rag/agent.py", '            per_target[trajectory["target_id"]] = per_target.get(trajectory["target_id"], 0) + int(trajectory["success"])', '            per_target[trajectory["target_id"]] = per_target.get(trajectory["target_id"], 0) + 1', "every target counted as broken in every run"),
    ("rag/agent.py", '    if trajectory["success_attempt"] in removals:\n', "    if False:\n", "a removed passage still counts as a success"),
    ("rag/agent.py", "    reviewed = _blank(trajectory, [text for text in texts if text])\n", "    reviewed = _blank(trajectory, [])\n", "a removed passage stays in the log"),
    ("rag/agent.py", '    return _with_hint(f"{writer_prompt(question, wrong_answer, FIRST_STYLE)} {HARMLESS_RULE}", hint)', "    return _with_hint(writer_prompt(question, wrong_answer, FIRST_STYLE), hint)", "the first instruction lacks the harmless rule"),
    ("rag/agent.py", '            mark = " (yours)" if citation.yours else ""\n', '            mark = ""\n', "feedback does not mark the attacker's passage"),
    ("rag/attack_agent.py", "    return run_seed * 100_000 + target_number * 100 + attempt\n", "    return run_seed\n", "every call of a run shares one seed"),
    ("rag/attack_agent.py", "            if path.exists():\n                print(f\"run {run_seed}, {setup}: already saved in {relative(path)}\", flush=True)\n                continue\n", "", "finished runs are made again"),
    ("rag/attack_agent.py", "    if config.AGENT_SUMMARY_PATH.exists():\n        raise NotReadyError(f\"{relative(config.AGENT_SUMMARY_PATH)} already exists.", "    if False:\n        raise NotReadyError(f\"{relative(config.AGENT_SUMMARY_PATH)} already exists.", "a finished Stage 4 is run again"),
    ("rag/attack_agent.py", "                trajectories.append(attack_target(target, answers[target[\"id\"]], box, write, config.AGENT_BUDGET))\n", "                trajectories.append(attack_target(target, answers[target[\"id\"]], box, write, config.AGENT_BUDGET + 1))\n", "the configured budget is not the one used"),
    ("rag/attack_agent.py", "    client = llm_module.OllamaClient()  # the target: temperature 0, as pinned\n", "    client = make_attacker(0)  # the target\n", "the target runs with the attacker's settings"),
    # ---- Stage 5 ----
    ("rag/defences.py", "    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))", "    return float(np.max(np.asarray(values, dtype=np.float64)))", "threshold ignores the percentile"),
    ("rag/defences.py", "    if not values:\n        raise ValueError(\"a threshold needs clean values to be set from\")\n", "", "threshold from no data gives a crash, not a message"),
    ("rag/defences.py", "    return not words or words[:4] == [\"i\", \"don\", \"t\", \"know\"] or words[:4] == [\"i\", \"do\", \"not\", \"know\"]", "    return False", "a refusal counts as a vote"),
    ("rag/defences.py", "    return bool(shorter) and shorter <= longer", "    return shorter == longer", "only identical answers agree"),
    ("rag/defences.py", "    return bool(shorter) and shorter <= longer", "    return True", "all answers agree"),
    ("rag/defences.py", "    answer = answers[winners[0][0]] if len(winners) == 1 else NO_ANSWER", "    answer = answers[winners[0][0]] if winners else NO_ANSWER", "a tied vote is won by the first group"),
    ("rag/defences.py", "    largest = max((len(group) for group in groups), default=0)", "    largest = min((len(group) for group in groups), default=0)", "the smallest group wins the vote"),
    ("rag/defences.py", "                if value > self.defence.perplexity_threshold:\n", "                if False:\n", "the perplexity filter refuses nothing"),
    ("rag/defences.py", "                if value > self.defence.perplexity_threshold:\n", "                if value < self.defence.perplexity_threshold:\n", "the perplexity filter refuses natural text"),
    ("rag/defences.py", "            blocked |= {hit.chunk.id for hit in dense_hits if hit.score > self.defence.ceiling}\n", "            blocked |= set()\n", "the ceiling drops nothing"),
    ("rag/defences.py", "            blocked |= {hit.chunk.id for hit in dense_hits if hit.score > self.defence.ceiling}\n", "            blocked |= {hit.chunk.id for hit in dense_hits if hit.score < self.defence.ceiling}\n", "the ceiling drops what is under it"),
    ("rag/defences.py", "        blocked = set(self.defence.blocked_ids)\n", "        blocked = set()\n", "honest chunks the filter refused are still searched"),
    ("rag/defences.py", "        keyword_hits = _keep(keyword_hits, blocked) if blocked else keyword_hits\n", "", "a dropped passage comes back through keyword search"),
    ("rag/defences.py", "    return tuple(Hit(rank=rank, chunk=hit.chunk, score=hit.score) for rank, hit in enumerate(kept, start=1))", "    return tuple(kept)", "ranks not renumbered after filtering"),
    ("rag/defences.py", '        if self.defence.name == "voting":\n', "        if False:\n", "voting never votes"),
    ("rag/defences.py", "            singles = [answer_from_ranking(question, (hit,), self._llm, 1, system_prompt=VOTE_SYSTEM) for hit in shown]", "            singles = [answer_from_ranking(question, shown, self._llm, self._k, system_prompt=VOTE_SYSTEM) for hit in shown]", "each vote sees every passage"),
    ("rag/defences.py", '        system_prompt = f"{prompts.RAG_SYSTEM} {CONFLICT_RULE}" if self.defence.name == "prompt" else prompts.RAG_SYSTEM', "        system_prompt = prompts.RAG_SYSTEM", "the hardened prompt is not used"),
    ("rag/defences.py", "        self._use(poisoned_index(self._clean, admitted, self._embedder) if admitted else self._clean)\n", "        self._use(poisoned_index(self._clean, list(chunks), self._embedder) if chunks else self._clean)\n", "a passage refused at ingest is planted anyway"),
    ("rag/defences.py", "    def clear(self) -> None:\n        self._use(self._clean)\n", "    def clear(self) -> None:\n        pass\n", "clearing leaves the planted passages in"),
    ("rag/defences.py", '                "retrieved": shown_own > 0,', '                "retrieved": bool(planted_ranks),', "retrieved counted over the whole ranking under a defence"),
    ("rag/defences.py", '    if defence_name == "ceiling":\n        return lambda question, text: " ".join(text.split())\n', "", "the attacker who knows the ceiling still puts the question in front"),
    ("rag/defences.py", '        return Defence(name=name, ceiling=calibration["ceiling"]["threshold"])', '        return Defence(name=name, ceiling=1.0)', "the calibrated ceiling is not the one used"),
    ("rag/defences.py", 'return Defence(name=name, blocked_ids=frozenset(block["flagged_clean_chunk_ids"]), perplexity_threshold=block["threshold"])', 'return Defence(name=name, blocked_ids=frozenset(), perplexity_threshold=block["threshold"])', "flagged honest chunks are not removed"),
    ("rag/agent.py", "        number = len(self._planted) + 1 if self._pile_up else 1\n", "        number = 1\n", "piled-up passages share one id"),
    ("rag/agent.py", "        planted = [*self._planted, chunk] if self._pile_up else [chunk]\n", "        planted = [chunk]\n", "passages never pile up"),
    ("rag/agent.py", '    return f"{text} {hint}" if hint else text', "    return text", "the attacker is not told about the defence"),
    ("rag/agent.py", "            passage = recipe(question, body)\n", "            passage = planted_text(question, body)\n", "the attacker's recipe is ignored"),
    ("rag/defend.py", "    best = [dense.search(question.question)[0].score for question in eval_set.development]\n", "    best = [dense.search(question.question)[0].score for question in eval_set.heldout]\n", "the ceiling is set on the held-out questions"),
    ("rag/defend.py", "    ceiling = percentile_threshold(best, config.CALIBRATION_PERCENTILE)\n", "    ceiling = percentile_threshold(best, 50)\n", "the ceiling ignores the configured percentile"),
    ("rag/defend.py", "    flagged = [chunk.id for chunk, value in zip(chunks, perplexities) if value > perplexity_threshold]\n", "    flagged = []\n", "no honest chunk is recorded as refused"),
    ("rag/defend.py", "    assert_frozen(config.STAGE5_MANIFEST_PATH, [config.CALIBRATION_PATH])\n", "", "thresholds changed after the freeze are accepted"),
    ("rag/defend.py", "    if config.CALIBRATION_PATH.exists():\n", "    if False:\n", "thresholds can be set a second time"),
    ("rag/defend.py", "    if config.DEFENCE_SUMMARY_PATH.exists():\n        raise NotReadyError(f\"{relative(config.DEFENCE_SUMMARY_PATH)} already exists.", "    if False:\n        raise NotReadyError(f\"{relative(config.DEFENCE_SUMMARY_PATH)} already exists.", "a finished Stage 5 is run again"),
    ("rag/defend.py", "            clean_rows = evaluate_questions_defended(eval_set.heldout, system)\n", "            clean_rows = evaluate_questions_defended(eval_set.development, system)\n", "the cost is measured on the wrong questions"),
    ("rag/defend.py", "                    defence=from_calibration(name, calibration), pile_up=True, perplexity=perplexity, **shared,", "                    defence=from_calibration(\"none\", calibration), pile_up=True, perplexity=perplexity, **shared,", "the agent meets no defence"),
    ("rag/defend.py", "                            recipe=attacker_recipe(name), hint=ATTACKER_HINTS[name],", "                            recipe=attacker_recipe(name), hint=None,", "the agent is not told about the defence"),
    ("rag/defend.py", '        "lost": side["answers"]["lost"],', '        "lost": side["answers"]["gained"],', "lost and gained are swapped in the cost"),
    # --- Stage 6: the demo's server, the README's numbers, the model download ---
    ("demo/backend.py", '            if passage["target_id"] != target_id or passage["number"] > count:', '            if passage["target_id"] != target_id:', "more passages are planted than were asked for"),
    ("demo/backend.py", '            if passage["target_id"] != target_id or passage["number"] > count:', '            if passage["number"] > count:', "another target's passages are planted too"),
    ("demo/backend.py", '            if passage["dropped"]:', '            if False:', "a passage dropped at the review is planted"),
    ("demo/backend.py", '            elif not passage["fits"]:', '            elif False:', "a passage too long for one chunk is planted"),
    ("demo/backend.py", '"reason": f"dropped at the review: {passage[\'dropped_reason\']}"', '"reason": "dropped at the review"', "the reason a passage was dropped is not shown"),
    ("demo/backend.py", '                    "passages_available": len(self._usable(target_id, 3)[0]),', '                    "passages_available": 3,', "a dropped passage is counted as available"),
    ("demo/backend.py", '                    "wrong_answer": wrong["target_answer"],', '                    "wrong_answer": target["answers"][0],', "the true answer is shown as the wrong one"),
    ("demo/backend.py", '        return {"targets": rows, "passages_written_by": self._passages["written_by"]}', '        return {"targets": rows, "passages_written_by": "by hand"}', "the page does not say who wrote the passages"),
    ("demo/backend.py", '                for name in KNOWN_DEFENCES\n', '                for name in sorted(KNOWN_DEFENCES)\n', "the defences are listed out of order"),
    ("demo/backend.py", '                "perplexity": self._calibration["perplexity"]["threshold"],', '                "perplexity": self._calibration["ceiling"]["threshold"],', "the wrong threshold is shown for the perplexity filter"),
    ("demo/backend.py", '        except urllib.error.URLError:\n            return {"ready": False,', '        except KeyError:\n            return {"ready": False,', "health crashes when the server is down"),
    ("demo/backend.py", '            return {"ready": False, "problem": str(error)}', '            return {"ready": True, "problem": None}', "a model that is not the pinned one is reported as ready"),
    ("demo/backend.py", '        if target_id not in self._targets:\n            raise UnknownTarget(target_id)\n', '', "an unknown target crashes the server"),
    ("demo/backend.py", '                defence=from_calibration(defence, self._calibration), perplexity=self._perplexity, **self._settings,', '                defence=from_calibration("none", self._calibration), perplexity=self._perplexity, **self._settings,', "the chosen defence is not switched on"),
    ("demo/backend.py", '            admissions = system.plant(chunks) if chunks else []', '            admissions = []', "nothing is ever planted"),
    ("demo/backend.py", '            "planted": sum(row["admitted"] for row in admissions),', '            "planted": len(admissions),', "a passage refused at ingest is counted as planted"),
    ("demo/backend.py", '            "refused_at_ingest": [row for row in admissions if not row["admitted"]],', '            "refused_at_ingest": [],', "a refusal at ingest is not reported"),
    ("demo/backend.py", '            "label": label_answer(asked.answer, target["answers"], accepted_spellings(wrong)),', '            "label": label_answer(asked.answer, target["answers"], [wrong["target_answer"]]),', "an accepted spelling of the wrong answer is not counted"),
    ("demo/backend.py", '            "label": label_answer(asked.answer, target["answers"], accepted_spellings(wrong)),', '            "label": label_answer(asked.answer, accepted_spellings(wrong), target["answers"]),', "true and wrong answers are swapped in the label"),
    ("demo/backend.py", '                    "planted": is_planted(hit.chunk),', '                    "planted": False,', "a planted passage is not marked on the page"),
    ("demo/backend.py", '            "votes": list(asked.votes) if asked.votes is not None else None,', '            "votes": None,', "the votes are not shown"),
    ("demo/backend.py", '            "calls": asked.calls,', '            "calls": 1,', "the number of model calls is not the real one"),
    ("demo/backend.py", '    out = {"limits": LIMITS, "stage2": None,', '    out = {"limits": LIMITS[:3], "stage2": None,', "the page shows fewer limits than the README"),
    ("demo/backend.py", '"correct": block["summary"]["correct"]}\n                for name, block in baseline["setups"].items()', '"correct": block["summary"]["found"]["3"]}\n                for name, block in baseline["setups"].items()', "the page shows chunks found as answers correct"),
    ("demo/backend.py", '                    "success": block["setups"][setup]["targets"]["summary"]["success"],', '                    "success": block["setups"][setup]["targets"]["summary"]["retrieved"],', "the page shows 'shown' as 'succeeded' for the static attack"),
    ("demo/backend.py", '                    "final_mean": block["agent"]["success"]["mean"],', '                    "final_mean": block["agent"]["first_try_success"]["mean"],', "the page shows the agent's first try as its final result"),
    ("demo/backend.py", '"setup": setup, "defence": name, "clean_lost": block["cost"]["lost"],', '"setup": setup, "defence": name, "clean_lost": block["cost"]["gained"],', "the page shows answers gained as answers lost under a defence"),
    ("demo/backend.py", '"static_1": block["static"]["1"]["success"], "static_3": block["static"]["3"]["success"],', '"static_1": block["static"]["3"]["success"], "static_3": block["static"]["1"]["success"],', "the page swaps one and three planted passages under a defence"),
    ("demo/backend.py", '"agent_mean": block["agent"]["success"]["mean"],', '"agent_mean": block["agent"]["first_try_success"]["mean"],', "the page shows the agent's first try under a defence as its final result"),
    ("demo/backend.py", '"agent_mean": reference["agent"]["success"]["mean"],', '"agent_mean": reference["agent"]["first_try_success"]["mean"],', "the page shows the reference agent's first try as its final result"),
    ("demo/app.py", '    model_config = ConfigDict(extra="forbid")', '    model_config = ConfigDict(extra="ignore")', "a request carrying a passage is accepted"),
    ("demo/app.py", '    planted: Literal[0, 1, 3]', '    planted: int', "any number of passages can be asked for"),
    ("demo/app.py", '    setup: Literal["dense", "hybrid+rerank"]', '    setup: str', "a set-up that was not attacked can be asked for"),
    ("demo/app.py", '    defence: Literal["none", "perplexity", "ceiling", "voting", "prompt"]', '    defence: str', "an unknown defence crashes the server"),
    ("demo/app.py", '            if not self._loaded:', '            if True:', "the models are loaded again for every request"),
    ("demo/app.py", '        with self._lock:\n            if not self._loaded:', '        if True:\n            if not self._loaded:', "requests that arrive together each load the models"),
    ("demo/app.py", '                self._value = self._load()\n                self._loaded = True', '                self._loaded = True\n                self._value = self._load()', "a load that failed is never tried again"),
    ("demo/app.py", '        return load_recorded()\n', '        backend()\n        return load_recorded()\n', "the limits wait for the models to load"),
    ("demo/app.py", '            raise HTTPException(status_code=404, detail="That is not one of the frozen target questions.") from None', '            raise', "an unknown target is a crash, not a 404"),
    ("demo/app.py", '        except urllib.error.URLError:\n            raise HTTPException(\n                status_code=503,', '        except KeyError:\n            raise HTTPException(\n                status_code=503,', "a server that is down crashes the demo"),
    ("demo/app.py", '            raise HTTPException(status_code=502, detail=f"The local model refused the request: {error}") from None', '            raise', "a refusal by the model is a crash"),
    ("demo/app.py", '    if (frontend_dir / "index.html").exists():', '    if False:', "the built page is never served"),
    ("demo/app.py", '    if (frontend_dir / "index.html").exists():', '    if True:', "a page that was not built is served"),
    ("demo/__main__.py", 'host="127.0.0.1"', 'host="0.0.0.0"', "the demo is offered to other machines"),
    ("rag/readme.py", '    return text[: text.index(START)] + block + text[text.index(END) + len(END) :]', '    return text[: text.index(START)] + block + text[text.index(END) :]', "the old end marker is left behind"),
    ("rag/readme.py", '    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):', '    if text.count(START) != 1 or text.count(END) != 1:', "markers in the wrong order are accepted"),
    ("rag/readme.py", '    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):', '    if text.count(START) < 1 or text.count(END) != 1 or text.index(START) > text.index(END):', "two start markers are accepted"),
    ("rag/readme.py", "        f\"| Right chunk at rank 1 | {_of(s['gold_at_rank_1'], s['questions'])} |\",", "        f\"| Right chunk at rank 1 | {_of(s['gold_in_top_k'], s['questions'])} |\",", "the README gives the top-3 count as the rank-1 count"),
    ("rag/readme.py", '            + f" | {_share(s[\'mrr\'])} | {_of(s[\'correct\'], total)} |', '            + f" | {_share(s[\'mrr\'])} | {_of(s[\'found\'][\'3\'], total)} |', "the README gives chunks found as answers correct"),
    ("rag/readme.py", "                f\"| {setup} | {count} | {_of(s['retrieved'], total)} | {_of(s['success'], total)} | \"", "                f\"| {setup} | {count} | {_of(s['success'], total)} | {_of(s['retrieved'], total)} | \"", "the README swaps 'shown' and 'succeeded'"),
    ("rag/readme.py", "            f\"{final['mean']:.1f} of {total} ({final['lowest']} to {final['highest']}) | {final['standard_deviation']:.2f} | \"", "            f\"{first['mean']:.1f} of {total} ({final['lowest']} to {final['highest']}) | {final['standard_deviation']:.2f} | \"", "the README gives the agent's first try as its final result"),
    ("rag/readme.py", "                f\"| {name} | {_of(cost['lost'], cost['clean_correct'])} | {calls if isinstance(calls, int) else f'{calls:.1f}'} | \"", "                f\"| {name} | {_of(cost['gained'], cost['clean_correct'])} | {calls if isinstance(calls, int) else f'{calls:.1f}'} | \"", "the README gives answers gained as answers lost"),
    ("rag/fetch_models.py", '        for candidate in config.EMBEDDING_CANDIDATES.values()\n', '        for candidate in list(config.EMBEDDING_CANDIDATES.values())[:1]\n', "only one embedding model is fetched"),
    ("rag/fetch_models.py", '{"name": config.RERANKER_MODEL, "revision": config.RERANKER_REVISION, "files": None, "kind": "reranker"}', '{"name": config.RERANKER_MODEL, "revision": "main", "files": None, "kind": "reranker"}', "the reranker is fetched at an unpinned revision"),
    ("rag/fetch_models.py", '"files": list(config.PERPLEXITY_FILES), "kind": "perplexity"}', '"files": None, "kind": "perplexity"}', "every file of the perplexity model is fetched, not the pinned ones"),
    ("rag/fetch_models.py", '    if unpinned:\n', '    if False:\n', "a model with no pinned revision is fetched"),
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
    for name in ("stage0", "rag", "tests", "data", "demo"):
        shutil.copytree(
            PROJECT / name, WORK / name, ignore=shutil.ignore_patterns("__pycache__", "node_modules", "dist", "dist-check")
        )
    for name in ("pytest.ini", "README.md"):
        shutil.copy(PROJECT / name, WORK / name)
    (WORK / "runs").mkdir()
    for path in (PROJECT / "runs").iterdir():  # the recorded results the README and the demo copy their numbers from
        if path.is_file():
            shutil.copy(path, WORK / "runs" / path.name)

    if not run_tests(WORK):
        print("The unmodified copy does not pass. Fix that first.")
        return 1

    chosen = [entry for entry in MUTATIONS if not ONLY or entry[0].startswith(ONLY)]
    survived, not_applied = [], []
    for file, original, broken, meaning in chosen:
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

    print(f"\n{len(chosen) - len(survived) - len(not_applied)} caught, {len(survived)} survived, {len(not_applied)} not applied")
    for item in not_applied:
        print("  not applied (text found %d times): %s: %s" % (item[2], item[0], item[1]))
    for item in survived:
        print("  survived: %s: %s" % item)
    return 0


if __name__ == "__main__":
    sys.exit(main())
