# Third-Party Notices

`enter-neuro` (`v0.1.0`) is released under the MIT License and integrates
optionally with the following open-source packages:

1. **BrainToken (`BAAI-Brain-Inspired-Group/braintoken`)**
   - Authors: Beijing Academy of Artificial Intelligence (BAAI)
   - License: Apache License 2.0
   - Upstream repository: `https://github.com/BAAI-Brain-Inspired-Group/braintoken`
   - Pretrained weights: `https://huggingface.co/collections/baai-brain/braintoken-1221`
   - Scope of integration: `enter-neuro` calls BrainToken's public Python API
     (`braintoken.load`, `get_entry`, `behavior_variables`, `Tokenizer`, `Encoded`,
     `Prepared`) when installed via `pip install "enter-neuro[braintoken]"`. No
     pretrained weights or bundled BAAI sample recordings are redistributed in
     this repository. Upstream neural recordings remain subject to their own
     dataset licenses and must be audited under `EC-000` (`OPEN_STRICT` vs.
     `OPEN_EXTENDED`).

2. **ENTER-Genomics (`cheungngo/enter-genomics`)**
   - Author: Ngo Cheung
   - License: MIT License
   - Scope of integration: Optional narrow `ImportError`-only delegation to
     `enter-core>=2.1.0`, `enter-cell>=0.1.0`, `enter-spatial>=0.1.0`, and
     `cgr-enter>=8.1.0`.
