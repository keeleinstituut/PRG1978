# Phrase semantic annotation

This project uses LLMs to classify candidate examples of Estonian elative constructions. It includes the annotation experiments on a 1,000-example sample and the application of the selected method to a larger dataset.

- [LLM API scripts and setup](LLM_API/README.md) cover the classifiers and their test inputs.
- [Prompts](prompts/README.md) contains the Estonian prompts used in the experiments and their English translations.
- [Gold standard](gold_standard/) contains the two human annotation workbooks.
- [Results](results/) contains model annotations, scores, human comparisons, and outputs for the larger reference-corpus sample, learner data, and textbooks.
- [Result analysis](result_analysis/) contains the interannotator agreement and model evaluation notebooks.

Open the notebooks with the Jupyter kernel working directory set to the `result_analysis/` folder. The notebooks use pandas, scikit-learn, and openpyxl.
