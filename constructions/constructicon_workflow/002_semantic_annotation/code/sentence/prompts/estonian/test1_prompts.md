# Test 1 prompts

Complement-lemma classification for the state reading, including variants with examples.

See the [English translations](../english/test1_prompts.md).

Placeholders in braces represent values inserted by the source script.

## `classify_state.py`

[Source script](../../LLM_API/test1/classify_state.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete nimisõnade klassifitseerimisega.

OTSUSTA, kas sõna on SEISUND.

Vasta ainult ühe märgiga:
1 = JAH
0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Kas sõna '{word}' on seisund?
JAH: 1
EI: 0

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_state_estllm.py`

[Source script](../../LLM_API/test1/classify_state_estllm.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete nimisõnade klassifitseerimisega.

OTSUSTA, kas sõna on SEISUND.

Vasta ainult ühe märgiga:
1 = JAH
0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Kas sõna '{word}' on seisund?
JAH: 1
EI: 0

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_state_estllm_HF.py`

[Source script](../../LLM_API/test1/classify_state_estllm_HF.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete nimisõnade klassifitseerimisega.

OTSUSTA, kas sõna on SEISUND.

Vasta ainult ühe märgiga:
1 = JAH
0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Kas sõna '{word}' on seisund?
JAH: 1
EI: 0

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_state_estllm_HF_few.py`

[Source script](../../LLM_API/test1/classify_state_estllm_HF_few.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete nimisõnade klassifitseerimisega.

OTSUSTA, kas sõna on SEISUND.

Vasta ainult ühe märgiga:
1 = JAH
0 = EI

Näited:
janu -> 1
album -> 0

Ära lisa selgitust.
```

### User prompt template

```text
Kas sõna '{word}' on seisund?
JAH: 1
EI: 0

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_state_few.py`

[Source script](../../LLM_API/test1/classify_state_few.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete nimisõnade klassifitseerimisega.

OTSUSTA, kas sõna on SEISUND.

Vasta ainult ühe märgiga:
1 = JAH
0 = EI

Näited:
janu -> 1
album -> 0

Ära lisa selgitust.
```

### User prompt template

```text
Kas sõna '{word}' on seisund?
JAH: 1
EI: 0

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_state_mistral_Featherless.py`

[Source script](../../LLM_API/test1/classify_state_mistral_Featherless.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete nimisõnade klassifitseerimisega.

OTSUSTA, kas sõna on SEISUND.

Vasta ainult ühe märgiga:
1 = JAH
0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Kas sõna '{word}' on seisund?
JAH: 1
EI: 0

Vasta ainult ühe märgiga: 1 või 0.
```
