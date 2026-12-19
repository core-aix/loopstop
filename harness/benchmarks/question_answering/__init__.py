"""The question-answering loops (GPQA Diamond, SuperGPQA, SciBench and TheoremQA): a
written solution reviewed and revised round by round, scored by whether its final answer
is correct under the benchmark's own rule. The roles (``question_answering.roles``) were
written for GSM8K (Cobbe et al., 2021) and its intrinsic self-correction prompt (Huang et
al., 2024); each benchmark has its own loader and scorer here."""
