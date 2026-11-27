# Vendored third-party code

`instruction_following_eval/` is copied byte-for-byte from google-research
(https://github.com/google-research/google-research/tree/master/instruction_following_eval),
revision `e6890f85757dd84e27ca6df2dd30651dafad28e0`, Apache License 2.0 (headers kept in each
file). It is the IFEval scorer and prompt set (`data/input_data.jsonl`, 541 prompts). Do not edit these files; bump the
IFEval task protocol version if they are ever replaced.

`open_instruct/if_functions.py` is copied byte-for-byte from allenai/open-instruct
(https://github.com/allenai/open-instruct/blob/ebbee2565cb9a1167049412dcbb5a75d9d967722/open_instruct/if_functions.py),
Apache License 2.0. These are the verifiers that `allenai/RLVR-IFeval` ground truths name
(`func_name`); they provide the IFEval-retain GRPO reward and the `ifeval_heldout` score. The
official google-research checker above remains the IFEval test-set scorer.
