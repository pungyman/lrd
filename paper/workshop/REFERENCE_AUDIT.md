# Reference audit for the workshop paper

Audit date: 2026-09-19

Scope: `paper/references.bib` and every active citation in `paper/workshop/main.tex`
and `paper/workshop/sections/*.tex`. This is a read-only scholarly audit: no manuscript
or bibliography entry was changed.

## Resolution status

All six recommendations were applied on 2026-09-19. The MATH split description and Qwen2.5
year were corrected; the two claim-to-source mismatches were narrowed; and both code-derived
claims now cite an exact analyzer revision (`059b57d8895a7ce5b525431b0abbff620ebd33f1`). Six
entries unused by any manuscript source were removed: `singh2025global`, `tikhonov2021heads`,
`li2025group`, `zhang2025less`, `bandarkar2026routing`, and `chen2026moe`.

The obsolete AAAI-27 manuscript was subsequently removed, allowing its four exclusive references
(`marshall2024refusal`, `nostalgebraist2020logit`, `schut2025english`, and `sun2024massive`) to be
removed as well. The shared bibliography now has 24 entries, all cited by the workshop paper. The
findings below preserve the pre-remediation audit record.

## Initial audit result

- 33 bibliography entries were inventoried.
- 23 entries are cited by the workshop paper; 10 are currently uncited.
- Every entry corresponds to a real work, model card, or technical artifact. No fabricated
  reference was found.
- One cited entry has a definite year error: `qwen2025qwen25` describes an arXiv report
  submitted in December 2024 but records `year = {2025}`.
- One uncited entry, `tikhonov2021heads`, is real but its BibTeX omits the canonical ACL
  Anthology DOI, pages, publisher, and proceedings URL.
- Five manuscript claims need attention before submission: one dataset-size statement, two
  source-scope mismatches, and two claims whose support comes from released code rather than
  the cited paper alone.

## Priority findings

### A. Definite corrections

1. **MATH dataset size is misstated.**

   Location: `sections/setup.tex`, around line 9.

   Current wording says that MATH "provides 7,500 competition-level problems." The canonical
   MATH paper says that the dataset contains **12,500** problems. The Zhao et al. experiment uses
   the **7,500-example training split** and translates that split into ten additional languages.

   Suggested wording:

   > We use the 7,500-problem training split of MATH, translated into ten additional languages
   > following Zhao et al. (2025), to estimate language subspaces.

   Evidence: [MATH paper](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/be83ab3ecd0db773eb2dc1b0a17836a1-Paper-round2.pdf),
   [Zhao et al. paper, Appendix F](https://arxiv.org/pdf/2505.15257).

2. **Qwen2.5 report year is wrong.**

   Location: `paper/references.bib`, key `qwen2025qwen25`.

   The cited arXiv identifier `2412.15115` was submitted on 19 December 2024. Unless a distinct
   2025 publication is being cited, use `year = {2024}` and consider replacing the organizational
   author with the canonical author list exported by arXiv. The citation key may remain unchanged
   if changing it would be inconvenient.

   Evidence: [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).

### B. Claim-to-source mismatches

3. **The Hewitt and Liang citation does not by itself support the behavioral-use claim.**

   Location: `sections/related.tex`, around line 21.

   Current wording:

   > Probing establishes that information is accessible to a readout, not that the model uses it
   > (Hewitt and Liang, 2019).

   Hewitt and Liang establish that probe accuracy can reflect probe capacity and introduce control
   tasks/selectivity. The stronger distinction between encoded information and behavioral use is
   stated directly by Elazar et al. (2021), which is cited later in the paragraph.

   Suggested action: cite both `hewitt2019probes` and `elazar2021amnesic`, or narrow the first
   sentence to probe capacity/selectivity.

   Evidence: [Hewitt and Liang](https://aclanthology.org/D19-1275/),
   [Elazar et al.](https://aclanthology.org/2021.tacl-1.10/).

4. **Dumas et al. does not specifically establish an English-favoring intermediate state.**

   Location: `sections/related.tex`, around line 9.

   Wendler et al. directly report that middle-layer predictions favor English equivalents for
   non-English prompts. Dumas et al. establish separability between output language and concepts,
   and evidence for language-agnostic concept representations, but their abstract and stated
   findings do not support the narrower "favor English concept realizations" wording.

   Suggested action: either cite only `wendler2024llamas` for the English-favoring claim, or split
   the sentence and cite Dumas et al. for language/concept separability.

   Evidence: [Wendler et al.](https://aclanthology.org/2024.acl-long.820/),
   [Dumas et al.](https://aclanthology.org/2025.acl-long.1536/).

### C. Claims supported by code, not clearly by the paper alone

5. **The `2 delta-accuracy + delta-fidelity` selection rule comes from released code.**

   Location: `sections/selection.tex`, around line 6.

   The formula is present in the official `grid_search_analyzer.py`: it computes
   `2 * score_improvement + rep_improvement` independently for each language. The published paper
   discusses grid search, accuracy, and fidelity but does not state this objective clearly in the
   inspected text.

   Suggested action: retain the claim but identify the source as the released analyzer, preferably
   with a repository URL and commit or archived snapshot. Do not imply that the formula is stated
   in the paper itself.

   Evidence: [official analyzer](https://github.com/MuyuenLP/Language-Reasoning-Disentangle/blob/main/mlrs/src/grid_search_analyzer.py).

6. **The fixed `+0.3/-0.3` schedule is not a single published reference setting.**

   Location: `sections/appendix.tex`, around lines 113--116.

   Zhao et al. specify the Qwen2.5-7B layer bands as 10--19 and 20--27 and describe a grid over
   middle-layer strengths `0..0.4` and upper-layer strengths `-0.4..0`. The released R1-Distill
   script sweeps `0, 0.1, 0.2, 0.3` against `0, -0.1, -0.2, -0.3`; it does not designate
   `+0.3/-0.3` as a universal selected schedule.

   Suggested wording:

   > We use a fixed `+0.3/-0.3` reference schedule within the layer bands and coefficient grid
   > released by Zhao et al.; their reported results instead select coefficients per language from
   > the grid.

   Evidence: [Zhao et al., Appendix F](https://arxiv.org/pdf/2505.15257),
   [released R1-Distill sweep](https://raw.githubusercontent.com/MuyuenLP/Language-Reasoning-Disentangle/main/scripts/r1-7b_mgsm.sh),
   [official analyzer](https://raw.githubusercontent.com/MuyuenLP/Language-Reasoning-Disentangle/main/mlrs/src/grid_search_analyzer.py).

## Verified quantitative attributions

- The four cited intervention deltas in the comparison table match the published all-language
  averages in Zhao et al. Table 1: Qwen2.5 `+0.94`, Qwen3-8B Thinking `+1.27`, R1-Distill-Qwen-7B
  `+2.40`, and GLM-Z1-9B `+1.52` accuracy points. Their fidelity changes also match.
- Re-averaging the published per-language rows over the manuscript's nine non-English/non-Chinese
  languages gives `+0.93`, `+1.38`, `+2.40`, and `+1.51`, matching the appendix.
- Zhao et al. Table 4 supports Qwen2.5-7B's 28 layers and the 10--19 / 20--27 layer bands.
- Zhao et al. Appendix F supports using 7,500 translated MATH training problems and the stated
  coefficient search ranges.
- Shi et al. support MGSM's 250 manually translated problems across ten non-English languages;
  the released MGSM train split contains eight localized exemplars per language, although the
  original paper's main experiments generally use six exemplars.

Primary evidence: [Zhao et al. proceedings record](https://proceedings.neurips.cc/paper_files/paper/2025/hash/372bd0e47f2d5bceca7e300e1446849c-Abstract-Conference.html),
[Zhao et al. full paper](https://arxiv.org/pdf/2505.15257),
[Shi et al. full paper](https://arxiv.org/pdf/2210.03057).

## Bibliography inventory

Legend: **verified** means identity and core metadata matched an authoritative proceedings,
publisher, arXiv, OpenReview, or official model page. It does not mean that every manuscript claim
using the source is valid; those are handled above.

| Key | Used? | Result | Notes / canonical source |
|---|---:|---|---|
| `zhao2025less` | yes | verified | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/372bd0e47f2d5bceca7e300e1446849c-Abstract-Conference.html); DOI, title, authors, and year match. |
| `belrose2023leace` | yes | verified | [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d066d21c619d0a78c5b557fa3291a8f4-Abstract-Conference.html). |
| `ravfogel2020null` | yes | verified | [ACL Anthology](https://aclanthology.org/2020.acl-main.647/). |
| `elazar2021amnesic` | yes | verified | [ACL Anthology](https://aclanthology.org/2021.tacl-1.10/). |
| `dobrzeniecka2025improving` | yes | verified | [ACL Anthology](https://aclanthology.org/2025.findings-acl.674/). |
| `xie2022discovering` | yes | verified | [ACL Anthology](https://aclanthology.org/2022.emnlp-main.379/). |
| `piratla2020efficient` | yes | verified | [PMLR](https://proceedings.mlr.press/v119/piratla20a.html). |
| `shi2022language` | yes | verified | ICLR 2023 publication metadata is correct; the key reflects the 2022 preprint. [arXiv](https://arxiv.org/abs/2210.03057). |
| `singh2025global` | no | verified | [ACL Anthology](https://aclanthology.org/2025.acl-long.919/). Remove if not expected to be cited. |
| `tikhonov2021heads` | no | incomplete | Real paper, but add DOI `10.18653/v1/2021.findings-acl.310`, pages `3534--3546`, publisher, and canonical URL if retained. [ACL Anthology](https://aclanthology.org/2021.findings-acl.310/). |
| `marshall2024refusal` | no | verified | [arXiv](https://arxiv.org/abs/2411.09003). Remove if not expected to be cited. |
| `wendler2024llamas` | yes | verified | [ACL Anthology](https://aclanthology.org/2024.acl-long.820/). |
| `zhao2024multilingualism` | yes | verified | [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1bd359b32ab8b2a6bbafa1ed2856cf40-Abstract-Conference.html). |
| `nostalgebraist2020logit` | no | verified | Real web essay, not peer reviewed. [Original post](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). Remove if not expected to be cited. |
| `dumas2025tongue` | yes | verified | [ACL Anthology](https://aclanthology.org/2025.acl-long.1536/). |
| `schut2025english` | no | verified | arXiv preprint. [arXiv](https://arxiv.org/abs/2502.15603). Remove if not expected to be cited. |
| `tang2024neurons` | yes | verified | [ACL Anthology](https://aclanthology.org/2024.acl-long.309/). |
| `sun2024massive` | no | verified | COLM 2024 paper. [OpenReview](https://openreview.net/forum?id=F7aAhfitX6). Remove if not expected to be cited. |
| `turner2023steering` | yes | verified | arXiv preprint. [arXiv](https://arxiv.org/abs/2308.10248). |
| `rimsky2024steering` | yes | verified | [ACL Anthology](https://aclanthology.org/2024.acl-long.828/). |
| `chang2022geometry` | yes | verified | [ACL Anthology](https://aclanthology.org/2022.emnlp-main.9/). |
| `hewitt2019probes` | yes | verified | [ACL Anthology](https://aclanthology.org/D19-1275/). |
| `naowarat2026framework` | yes | verified | [ACL Anthology](https://aclanthology.org/2026.conll-main.34/). |
| `li2025group` | no | verified | [ACL Anthology](https://aclanthology.org/2025.findings-acl.87/). Remove if not expected to be cited. |
| `zhang2025less` | no | verified | [ACL Anthology](https://aclanthology.org/2025.acl-long.878/). Remove if not expected to be cited. |
| `bandarkar2026routing` | no | verified | [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1b558190825286a3defcc78d02fa2189-Abstract-Conference.html). Remove if not expected to be cited. |
| `chen2026moe` | no | verified | arXiv preprint. [arXiv](https://arxiv.org/abs/2601.14050). Remove if not expected to be cited. |
| `hendrycks2021math` | yes | verified | [NeurIPS Datasets and Benchmarks](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/be83ab3ecd0db773eb2dc1b0a17836a1-Paper-round2.pdf). Manuscript wording needs the split correction noted above. |
| `cobbe2021gsm8k` | yes | verified | [arXiv](https://arxiv.org/abs/2110.14168). |
| `qwen2025qwen25` | yes | correct work, wrong year | [arXiv](https://arxiv.org/abs/2412.15115); change 2025 to 2024 unless citing another publication. |
| `qwen2025qwen3` | yes | verified | [arXiv](https://arxiv.org/abs/2505.09388). |
| `deepseek2025r1` | yes | verified | [arXiv](https://arxiv.org/abs/2501.12948). |
| `zai2025glmz1` | yes | verified with naming caveat | Official repository slug is `GLM-Z1-9B-0414`; its model-card heading says `GLM-4-Z1-9B-0414`. Preserve the stable URL and consider recording a model-card revision. [Model card](https://huggingface.co/zai-org/GLM-Z1-9B-0414). |

## Recommended manual follow-up

1. Read the exact passages for the five priority findings above and approve the proposed wording.
2. Decide whether the 10 uncited entries belong to a planned section. If not, remove them so the
   bibliography is easier to maintain and reviewers do not infer missing discussion.
3. Pin the Zhao et al. GitHub evidence to a commit or archive it (for example with Software
   Heritage or Zenodo); the current manuscript makes reproducibility claims based on mutable files
   on the repository's default branch.
4. For each central citation, record a PDF page/section in a private evidence ledger. The highest
   priority sources are Zhao et al., LEACE, Naowarat et al., and the MGSM/MATH dataset papers.
5. Re-run this audit after bibliography cleanup and after any related-work rewrite.
