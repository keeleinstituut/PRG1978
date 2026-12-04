# Test 3 prompts

Definition-based classification of experiencer and possessive clauses, including variants with sentence context.

See the [English translations](../english/test3_prompts.md).

Placeholders in braces represent values inserted by the source script.

## `classify_ownership_def_instance_form.py`

[Source script](../../LLM_API/test3/classify_ownership_def_instance_form.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

Sulle antakse täpselt üks osalause.
OTSUSTA, kas osalause vastab definitsioonile: OMAJALAUSE (nt Mul on koer): “Alalütlevas käändes omaja omab midagi konkreetset või abstraktset.”

Vasta ainult ühe märgiga:

1 = JAH

0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Analüüsitav osalause: "{instance_form}"

OTSUSTA, kas osalause vastab definitsioonile: OMAJALAUSE (nt Mul on koer): “Alalütlevas käändes omaja omab midagi konkreetset või abstraktset.”

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_ownership_def_instance_form_long.py`

[Source script](../../LLM_API/test3/classify_ownership_def_instance_form_long.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

Sulle antakse täpselt üks osalause.
OTSUSTA, kas osalause vastab definitsioonile: OMAJALAUSE (nt Mul on koer): “Alalütlevas käändes omaja omab midagi konkreetset või abstraktset.”

Vasta ainult ühe märgiga:

1 = JAH

0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Analüüsitav osalause: "{instance_form_long}"

OTSUSTA, kas osalause vastab definitsioonile: OMAJALAUSE (nt Mul on koer): “Alalütlevas käändes omaja omab midagi konkreetset või abstraktset.”

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_ownership_def_instance_form_long_sentence.py`

[Source script](../../LLM_API/test3/classify_ownership_def_instance_form_long_sentence.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

Sulle antakse üks lause ja selles esinev osalause.
OTSUSTA, kas lauses esinev osalause vastab definitsioonile: OMAJALAUSE (nt Mul on koer): “Alalütlevas käändes omaja omab midagi konkreetset või abstraktset.”

Vasta ainult ühe märgiga:

1 = JAH

0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
OTSUSTA, kas lauses {sentence} esinev osalause {instance_form_long} vastab definitsioonile OMAJALAUSE (nt Mul on koer): “Alalütlevas käändes omaja omab midagi konkreetset või abstraktset.”

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_ownership_def_instance_form_sentence.py`

[Source script](../../LLM_API/test3/classify_ownership_def_instance_form_sentence.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

Sulle antakse üks lause ja selles esinev osalause.
OTSUSTA, kas lauses esinev osalause vastab definitsioonile: OMAJALAUSE (nt Mul on koer): “Alalütlevas käändes omaja omab midagi konkreetset või abstraktset.”

Vasta ainult ühe märgiga:

1 = JAH

0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
OTSUSTA, kas lauses {sentence} esinev osalause {instance_form} vastab definitsioonile OMAJALAUSE (nt Mul on koer): “Alalütlevas käändes omaja omab midagi konkreetset või abstraktset.”

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_ownership_def_instance_lemma.py`

[Source script](../../LLM_API/test3/classify_ownership_def_instance_lemma.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

Sulle antakse täpselt üks osalause.
OTSUSTA, kas osalause vastab definitsioonile: OMAJALAUSE (Mul on koer): “Alalütlevas käändes omaja omab midagi konkreetset või abstraktset.”

Vasta ainult ühe märgiga:

1 = JAH

0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Analüüsitav osalause: "{instance_lemma}"

OTSUSTA, kas osalause vastab definitsioonile: OMAJALAUSE (Mul on koer): “Alalütlevas käändes omaja omab midagi konkreetset või abstraktset.”

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_state_def_instance_form.py`

[Source script](../../LLM_API/test3/classify_state_def_instance_form.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

Sulle antakse täpselt üks lause.
OTSUSTA, kas osalause vastab definitsioonile: KOGEJALAUSE (Mul on janu): “Alalütlevas käändes kogeja kogeb seisundit või selle muutust.”

Vasta ainult ühe märgiga:

1 = JAH

0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Analüüsitav lause: "{instance_form}"

OTSUSTA, kas osalause "{instance_form}" vastab definitsioonile: KOGEJALAUSE (nt Mul on janu): “Alalütlevas käändes kogeja kogeb seisundit või selle muutust.”

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_state_def_instance_form_long.py`

[Source script](../../LLM_API/test3/classify_state_def_instance_form_long.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

Sulle antakse täpselt üks lause.
OTSUSTA, kas osalause vastab definitsioonile: KOGEJALAUSE (Mul on janu): “Alalütlevas käändes kogeja kogeb seisundit või selle muutust.”

Vasta ainult ühe märgiga:

1 = JAH

0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Analüüsitav lause: "{instance_form_long}"

OTSUSTA, kas osalause "{instance_form_long}" vastab definitsioonile: KOGEJALAUSE (nt Mul on janu): “Alalütlevas käändes kogeja kogeb seisundit või selle muutust.”

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_state_def_instance_form_long_sentence.py`

[Source script](../../LLM_API/test3/classify_state_def_instance_form_long_sentence.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

Sulle antakse üks lause ja selles esinev osalause.
OTSUSTA, kas lauses esinev osalause vastab definitsioonile: KOGEJALAUSE (Mul on janu): “Alalütlevas käändes kogeja kogeb seisundit või selle muutust.”

Vasta ainult ühe märgiga:

1 = JAH

0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
OTSUSTA, kas osalause "{instance_form_long}" lauses "{sentence}" vastab definitsioonile: KOGEJALAUSE (Mul on janu): “Alalütlevas käändes kogeja kogeb seisundit või selle muutust.”

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_state_def_instance_form_sentence.py`

[Source script](../../LLM_API/test3/classify_state_def_instance_form_sentence.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

Sulle antakse üks lause ja selles esinev osalause.
OTSUSTA, kas lauses esinev osalause vastab definitsioonile: KOGEJALAUSE (Mul on janu): “Alalütlevas käändes kogeja kogeb seisundit või selle muutust.”

Vasta ainult ühe märgiga:

1 = JAH

0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
OTSUSTA, kas osalause "{instance_form}" lauses "{sentence}" vastab definitsioonile: KOGEJALAUSE (nt Mul on janu): “Alalütlevas käändes kogeja kogeb seisundit või selle muutust.”

Vasta ainult ühe märgiga: 1 või 0.
```

## `classify_state_def_instance_lemma.py`

[Source script](../../LLM_API/test3/classify_state_def_instance_lemma.py)

### System prompt

```text
Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

Sulle antakse täpselt üks lause.
OTSUSTA, kas osalause vastab definitsioonile: KOGEJALAUSE (Mul on janu): “Alalütlevas käändes kogeja kogeb seisundit või selle muutust.”

Vasta ainult ühe märgiga:

1 = JAH

0 = EI

Ära lisa selgitust.
```

### User prompt template

```text
Analüüsitav lause: "{instance_lemma}"

OTSUSTA, kas osalause "{instance_lemma}" vastab definitsioonile: KOGEJALAUSE (Mul on janu): “Alalütlevas käändes kogeja kogeb seisundit või selle muutust.”

Vasta ainult ühe märgiga: 1 või 0.
```
