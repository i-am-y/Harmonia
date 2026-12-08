# Harmonia

*Physically Constrained EXAFS Fitting and Evidence-Grounded Reporting*

This repository contains the command-line implementation of the Harmonia fitting and reporting workflow described in the manuscript. The two entry points share the scientific solver and validation code.

| Entry point | Workflow |
| --- | --- |
| `harmonia-paper` | Read a measured spectrum and a candidate structure, run bounded agent/tool interaction, and build a report with source review. |
| `xafs-science-mcp` | Expose spectrum inspection, independent-point estimation, FEFF path generation, fitting, validation, compatible-fit comparison, and evidence export to MCP clients. |

The command-line workflow freezes the k and R windows before the first fit. It uses FEFF for scattering paths and Larch for numerical fitting. The result includes the fit verdict and the support status of requested quantities. Bond lengths are conditional on the candidate structure. Quantitative coordination numbers require an applicable, independently reviewed amplitude calibration and propagated uncertainty.

The report workflow uses WeKnora keyword and dense-vector retrieval over approved evidence. The proposer and reviewer work with source-bound claims. Targeted supplementation can use graph expansion against the same reviewed document versions. The command-line configuration allows up to three rounds of debate and two supplementary retrieval batches. The generated run records its actual completion or unresolved status.

## Install and configure

Use an environment with working Larch and FEFF executables.

```text
python -m pip install ".[workbench,mcp,dev]"
```

Create a private `.env` from `.env.example` for the model API and WeKnora service. The command-line profile uses the configured `deepseek-v4-flash` endpoint. Set `XAFS_WORKBENCH_TOKENIZER` to the local BGE-M3 `tokenizer.json` used for context budgeting. This can be the tokenizer file from a local Hugging Face snapshot.

Full report generation uses a prepared WeKnora library with keyword and vector indexes. Graph supplementation uses the library's graph index. `XAFS_WEKNORA_ROOT` points to the local reviewed-evidence workspace, with the following layout.

| Path relative to the workspace | Contents |
| --- | --- |
| `evidence/weknora/unified_scope.json` | The WeKnora knowledge base identity. |
| `evidence/weknora/active_versions.json` | The knowledge base and its active reviewed versions. |
| `evidence/weknora/unified_imports/` | The approved version records linked to native WeKnora documents. |
| `evidence/weknora/unified_chunks/` | The mappings from native WeKnora chunks to approved source passages. |
| `project/knowledge_base/` | Reviewed source text and the PDF files required for source verification. |

Set `XAFS_WEKNORA_ACCOUNT_FILE` to your private account JSON with `email` and `password`. The retrieval code consumes the reviewed library. Knowledge-base preparation and the upstream Wiki service are separate parts of the workflow described in the manuscript.

## Run a case

Copy `examples/case.example.json`. Provide your own measured spectrum, candidate CIF, research question and supported fit windows. Case paths resolve relative to the manifest. The template records the model and window settings of the Co₃O₄ example.

```text
harmonia-paper your-case.json --check-inputs
harmonia-paper your-case.json --workdir ../your-run-directory
```

A case can also identify a candidate with `candidate_id` and `--catalog reviewed-candidates.json`. The catalogue has a `candidates` mapping whose entries contain `cif`, `absorber`, `source` and `sha256`. CIF paths resolve relative to the catalogue. The selected structure and its provenance are recorded in the run.

Progressive memory is enabled by default and stores the index, summaries and trace in the run workspace. Set `"l1_memory_mode": "baseline"` in a case to use the baseline prompt history. The separate reviewed experience store uses the same work directory.

Set `"fit_constraints": "bounded"` to use the D-arm solver bounds on path variance and energy offset. The standard-amplitude constraint applies when coordination is fixed in the calibration model. The Co₃O₄ template uses the native solver. Task acceptance remains subject to the scientific gate and the requested-quantity checks.

## Benchmark baseline

[RLEF 1.0](benchmarks/rlef-1.0/) by Longfei Hu is included as a standalone EXAFS fitting baseline.
Its source uses the [MIT license](benchmarks/rlef-1.0/LICENSE). See the
[RLEF installation guide](benchmarks/rlef-1.0/docs/installation.md) to run it.

## Component tests

Run `python -m pytest` to check the input contract, memory access, reviewed-version binding, tokenizer setup and scientific MCP interfaces. The tests generate synthetic fixtures locally. The case template contains configuration only. Operators supply their own runtime inputs, knowledge library and calibration records.

The manuscript and its Supplementary Information describe the historical experiments and their evaluation cohorts. This source package provides the command-line workflow and its component tests.
