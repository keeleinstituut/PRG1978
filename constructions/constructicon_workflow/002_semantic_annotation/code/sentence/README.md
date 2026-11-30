# Sentence semantic annotation

This project contains the October 2026 experiments on semantic annotation of Estonian be-verb constructions. The experiments test state and ownership readings using inputs at the lemma, phrase, and sentence levels.

- [Classifier scripts](LLM_API/) are grouped into three experiments. Test 1 classifies complement lemmas for the state reading. Test 2 compares input representations for state classification. Test 3 uses definitions to classify state and ownership. The prompts are embedded in the scripts.
- [Test data](LLM_API/test_data/) contains the 1,000-example sample, the source workbook, and the text inputs prepared for the classifiers.
- [Model outputs](results/reference_corpus_data/be_verb_experiment_1000/model_annotations/) contains the original model responses in the katse1, katse2, and katse3 folders. The katse3 folder also contains the intermediate NO lists.

## Run a sentence query

Run `run_sentence_query.py` from this directory with Python 3.9 or newer. Set the API credential in your environment or pass a credentials file with `--env-file`.

| `--service-provider` | Credential |
| --- | --- |
| `openrouter` | `OPENROUTER_API_KEY` |
| `featherless` | `FEATHERLESS_API_KEY` |
| `huggingface` | `HF_TOKEN` |

```powershell
python run_sentence_query.py --input-file LLM_API/test_data/sentence_unique.txt `
  --prompt_text 'Kas lause väljendab seisundit? Vasta ainult JAH või EI. {input}' `
  --model_name google/gemma-4-31b-it --service-provider openrouter `
  --output-file results/state-sample.csv --limit 5
```

Use `{input}` to place the input in the prompt. If omitted, the runner appends the input after the prompt. Use `--prompt-file` for a saved or multiline prompt.

Plain TXT files supply one item per nonempty line. A CSV or TSV with multiple columns needs one `--input-column` per field to send. Use the same option for delimited TXT files. For example, `--input-column instance_form --input-column sentence` sends the form and sentence together.

The output is a semicolon-delimited CSV with `input`, `answer`, and `run_id` columns. Answers are saved as the model returns them. To continue an existing output, reuse the same input, prompt, model, provider, and generation settings with `--resume`. You can raise or omit `--limit` when resuming. The limit counts from the start of the input.

The original experiment scripts document their individual prompts and settings.
