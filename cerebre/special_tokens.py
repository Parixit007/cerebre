"""Special tokens. IDs are fixed (0..7) so the model and tokenizer always agree."""

PAD = "<pad>"
UNK = "<unk>"
MASK = "<mask>"
BOS = "<bos>"
EOS = "<eos>"
USER = "<user>"
ASSISTANT = "<assistant>"
DOC = "<doc>"  # reserved for a possible retrieval add-on

SPECIAL_TOKENS = [PAD, UNK, MASK, BOS, EOS, USER, ASSISTANT, DOC]

PAD_ID, UNK_ID, MASK_ID, BOS_ID, EOS_ID, USER_ID, ASSISTANT_ID, DOC_ID = range(len(SPECIAL_TOKENS))

# Tokens the denoiser must never output (SUBS parameterization + structural tokens).
NEVER_PREDICT_IDS = [PAD_ID, UNK_ID, MASK_ID, BOS_ID, USER_ID, ASSISTANT_ID, DOC_ID]
