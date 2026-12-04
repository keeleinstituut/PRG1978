# Sentence annotation results

These files record the October 2026 experiments on a 1,000-example reference-corpus sample of Estonian be-verb constructions.

- [Test 1](ref_corpus_data/be_verb_1000/model_annot/test1/) classifies complement lemmas for the state reading.
- [Test 2](ref_corpus_data/be_verb_1000/model_annot/test2/) compares input representations for state classification.
- [Test 3](ref_corpus_data/be_verb_1000/model_annot/test3/) uses definitions to classify state and ownership. This folder also contains intermediate NO lists.

The result CSV filenames pair the model name with the test input or task, as in [gpt-5.5_sent_v2.csv](ref_corpus_data/be_verb_1000/model_annot/test2/gpt-5.5_sent_v2.csv).

See the [sentence project README](../README.md) for the classifier scripts and how to run a query.
