## Declarations

**Funding.** No funds, grants or other support were received.

**Competing interests.** The authors have no relevant financial or non-financial interests to disclose.

**Ethics approval and consent to participate/publish.** Not applicable.

**Author contributions.** **Ibrahim Onuralp Yigit:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **Feza Buzluca:** Conceptualization, Methodology, Validation, Writing – review and editing, Supervision.

**Data and code availability.** The SaG framework is available at https://github.com/onuralpyigit/software-as-a-graph [16], release `edt-sosym-submission-v1`. The repository contains Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`), the study protocols (`docs/research/fidelity/PREREGISTRATION.md`), the topologies generated for the confirmatory study (`data/scenarios_confirmatory/`), the run manifests, logs and result summaries (`results/`, mapped to studies and tables in `results/README.md`), the three standalone applications (`examples/independent_*`) and the reproduction scripts (`reproduce/`). The sealed traces of Parts III–VI (606 MiB) are archived on Zenodo (https://doi.org/10.5281/zenodo.25668453). The Study 1 traces (about 12 GB) are archived there separately (https://doi.org/10.5281/zenodo.25668455).

**Prior and concurrent work.** This paper extends the graph model of Yigit & Buzluca [17]. A companion manuscript is under review at the Journal of Systems and Software [18]. Section 1 lists the shared background; the two manuscripts report no common experimental result. A separate tool paper in preparation covers modelling, diagnosis and refactoring. It does not include the twin method or experiments presented here.

**Use of generative AI.** During the preparation of this work, the authors used Anthropic's Claude (including Claude Opus 5.5 and 5.6) and Google's Gemini (including Gemini Neon and Hydrogen) to draft and revise manuscript text, for LaTeX typesetting and formatting, for internal peer-review checks, and to develop reproduction and analysis scripts. The authors proposed the hypotheses of the confirmatory study and approved the experiment plan before execution. The hypotheses were tested with AI assistance. Working from that plan, a Gemini-based coding assistant drafted the protocol text, wrote the study scripts, and launched the container runs and the analysis. It also diagnosed the fault in the discarded first sweep and made the corrections described in Table S5c. The authors reviewed, edited and verified the AI-assisted text, code, figures and reported numbers against archived experimental artefacts and automated tests. The research questions, the interpretation of results and all scientific claims are the authors' own, and the authors take full responsibility for the content of the publication.
