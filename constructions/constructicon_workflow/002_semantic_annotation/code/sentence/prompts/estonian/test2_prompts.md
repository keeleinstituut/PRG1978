# Test 2 prompts

State classification across lemma, phrase, clause, and sentence input representations.

See the [English translations](../english/test2_prompts.md).

Placeholders in braces represent values inserted by the source script.

## `classify_instance_form.py`

[Source script](../../LLM_API/test2/classify_instance_form.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.



OTSUSTA, kas küsitud sõna väljendab lauses teise küsitud sõna seisundit.



Vasta ainult ühe märgiga:

1 = JAH

0 = EI



Ära lisa selgitust.
```

### User prompt template

```text
Kas lauses {instance_form} väljendab sõna {comp3_form} sõna {comp1_form} seisundit?

JAH: 1

EI: 0



Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_instance_form_long.py`

[Source script](../../LLM_API/test2/classify_instance_form_long.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.



OTSUSTA, kas küsitud sõna väljendab osalauses teise küsitud sõna seisundit.



Vasta ainult ühe märgiga:

1 = JAH

0 = EI



Ära lisa selgitust.
```

### User prompt template

```text
Kas osalauses {instance_form_long} väljendab sõna {comp3_form} sõna {comp1_form} seisundit?

JAH: 1

EI: 0

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_instance_lemma.py`

[Source script](../../LLM_API/test2/classify_instance_lemma.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

OTSUSTA, kas küsitud sõna väljendab lauses teise küsitud sõna seisundit.

Vasta ainult ühe märgiga:
1 = JAH
0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Kas lauses {instance_lemma} väljendab sõna {comp3_form} sõna {comp1_form} seisundit?
JAH: 1
EI: 0

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_sentence.py`

[Source script](../../LLM_API/test2/classify_sentence.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.



OTSUSTA, kas küsitud sõna väljendab lauses teise küsitud sõna seisundit.



Vasta ainult ühe märgiga:

1 = JAH

0 = EI



Ära lisa selgitust.
```

### User prompt template

```text
Kas lauses {sentence} väljendab sõna {comp3_form} sõna {comp1_form} seisundit?

JAH: 1

EI: 0

Vasta ainult ühe märgiga: 1 või 0.
```
