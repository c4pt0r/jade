# Small data files shipped with jade

`tools/download.sh` installs these into the data directory (`$JADE_DATA`, default `~/jade-data`) next to the
downloaded weights.

| file | origin |
|---|---|
| `dflash2/qwen4-mtp.txt` | the base draft vocabulary (token ids by frequency tier), from Basalt v0.7.1 (`data/draft-vocab/qwen4-mtp.txt`). MIT License, Copyright (c) 2026 Jesús Gulfo (`LICENSE.basalt`). |
| `dflash2/extra_vocab.txt` | ours: tokens of local Chinese / English text and code that the base list lacks, appended to the draft vocabulary. |
