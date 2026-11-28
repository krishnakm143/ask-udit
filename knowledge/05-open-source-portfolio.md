# Open-source portfolio projects (GitHub)
Each repo runs end-to-end offline with tests, Docker, CI and an evaluation script; with a Groq or Anthropic API key the LLM steps run on that provider.
Project metrics are measured on synthetic data written for the projects.
The build tool may regenerate this file from each project's README; see projects/ for details.

- TrialMatch (clinical-trial-matcher), Healthcare: hybrid BM25 + dense retrieval with RRF and criterion-level LLM eligibility reasoning with evidence; deterministic hard filters; safety-first status logic.
- FinAgent Research (finagent-research), Finance: LangGraph multi-agent equity research (planner, parallel analysts, synthesizer, critic loop) with grounded numeric claims and DCF tools.
- ContractGuard (contract-guard), Legal: clause segmentation, classification (TF-IDF + logistic regression + LLM refinement), playbook risk scoring and redlines.
- EvalForge (evalforge), LLMOps: YAML regression suites, deterministic and LLM-as-judge metrics, baseline comparison and CI gating.
- FraudShield (fraudshield-ml), Fintech ML: leakage-safe velocity features, gradient boosting, cost-based thresholds, explanations and PSI drift monitoring.
- PR Sentinel (pr-sentinel), Developer tools: AI pull-request reviewer combining AST static analysis with LLM review; SARIF and GitHub Action.
- Socratic Tutor (socratic-tutor), EdTech: Bayesian Knowledge Tracing, prerequisite skill graph, Socratic hint ladder with answer-leak guardrail.
- Supply Chain Copilot (supplychain-copilot), Retail: quantile demand forecasting with backtesting, inventory policy, LangGraph analyst agent.
- PromptShield (promptshield), AI security: layered prompt-injection, jailbreak and PII defense with a guardrail proxy.
- GraphRAG Scholar (graphrag-scholar), Research: knowledge-graph RAG for multi-hop questions, compared against vector-only RAG.
- ClaimFlow (claimflow-docai), Insurance: agentic claim processing with document extraction, validation, fraud signals and human-in-the-loop.
- Ask Udit (ask-udit): this agent, built by Udit. A LangGraph agent (Python, FastAPI) with hybrid retrieval, tool calling, job-fit analysis,
  lead capture and input/output guardrails; the live demo runs on an open-weight model served by Groq and is deployed on Render.
