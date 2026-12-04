# Test 2 prompt translations

State classification across lemma, phrase, clause, and sentence input representations.

See the [Estonian originals](../estonian/test2_prompts.md).

Placeholders in braces represent values inserted by the source script.

## `classify_instance_form.py`

[Source script](../../LLM_API/test2/classify_instance_form.py)

### System prompt

```text
You are a lexicographer who analyzes Estonian sentences.

DECIDE whether, in the sentence, the first specified word expresses the state of the second specified word.

Answer with a single character only:
1 = YES
0 = NO

Do not add an explanation.
```

### User prompt template

```text
In the sentence {instance_form}, does the word {comp3_form} express the state of {comp1_form}?
YES: 1
NO: 0

Answer with a single character only: 1 or 0.
```

## `classify_instance_form_long.py`

[Source script](../../LLM_API/test2/classify_instance_form_long.py)

### System prompt

```text
You are a lexicographer who analyzes Estonian sentences.

DECIDE whether, in the clause, the first specified word expresses the state of the second specified word.

Answer with a single character only:
1 = YES
0 = NO

Do not add an explanation.
```

### User prompt template

```text
In the clause {instance_form_long}, does the word {comp3_form} express the state of {comp1_form}?
YES: 1
NO: 0

Answer with a single character only: 1 or 0.
```

## `classify_instance_lemma.py`

[Source script](../../LLM_API/test2/classify_instance_lemma.py)

### System prompt

```text
You are a lexicographer who analyzes Estonian sentences.

DECIDE whether, in the sentence, the first specified word expresses the state of the second specified word.

Answer with a single character only:
1 = YES
0 = NO

Do not add an explanation.
```

### User prompt template

```text
In the sentence {instance_lemma}, does the word {comp3_form} express the state of {comp1_form}?
YES: 1
NO: 0

Answer with a single character only: 1 or 0.
```

## `classify_sentence.py`

[Source script](../../LLM_API/test2/classify_sentence.py)

### System prompt

```text
You are a lexicographer who analyzes Estonian sentences.

DECIDE whether, in the sentence, the first specified word expresses the state of the second specified word.

Answer with a single character only:
1 = YES
0 = NO

Do not add an explanation.
```

### User prompt template

```text
In the sentence {sentence}, does the word {comp3_form} express the state of {comp1_form}?
YES: 1
NO: 0

Answer with a single character only: 1 or 0.
```
