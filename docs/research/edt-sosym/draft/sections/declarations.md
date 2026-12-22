## Declarations

**Funding.** No funds, grants or other support were received.

**Competing interests.** The authors have no relevant financial or non-financial competing interests to declare.

**Ethics approval and consent to participate/publish.** Not applicable.

**Author contributions.** **Ibrahim Onuralp Yigit:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **Feza Buzluca:** Conceptualization, Methodology, Validation, Writing – review and editing, Supervision.

**Data and code availability.** The SaG framework, Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`, Tables S1–S28), unified study protocols (`docs/research/fidelity/PREREGISTRATION.md`, stored in our public Git repository—not an external registry; commit-vs.-run timeline in Table S5c), unseen confirmatory topologies (`data/scenarios_confirmatory/`), SHA-256 sweep manifests, attempt logs and summary JSONs for Parts III–VI (`results/*/manifest.json`, `attempts.jsonl`, `summary.json`), all three standalone apps (`examples/independent_*`) and reproduction/packaging scripts are publicly available on GitHub at https://github.com/onuralpyigit/software-as-a-graph [17], pinned at release tag `edt-sosym-submission-v1`. The full binary SHA-256-sealed `.jsonl.gz` trace archives (Parts III–VI, 606 MiB; plus Study 1 archived traces) are packaged via `reproduce/package_zenodo_archive.py` and deposited in a versioned Zenodo archive (**[TBD: Zenodo DOI]**).

**Prior and concurrent work.** Dependency derivation extends Yigit & Buzluca [18]. A companion manuscript under review at JSS uses the failure simulators as ranking oracles for learned criticality prediction without sharing results, and a separate tool paper in preparation covers modelling, diagnosis and refactoring without overlapping this twin method or evaluation.

**Use of generative AI.** During the preparation of this work, the authors used Anthropic's Claude (including Claude Opus 5.5) and Google's Gemini (including Gemini Neon and Hydrogen) to assist with manuscript revision suggestions, LaTeX typesetting and formatting, internal peer-review checks, and development of reproduction and analysis scripts. All AI-assisted text, code, figures, and reported numbers were reviewed, edited, and verified by the authors against archived experimental artifacts and automated tests. The study design, experimental execution, interpretation of results, and all scientific claims are the authors' own, and the authors take full responsibility for the content of the publication.
