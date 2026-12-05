# Agents Towards Production

Agents Towards Production by Nir Diamant is an open-source playbook for turning AI agents into real products. It teaches each building block of a production agent stack through runnable tutorials, each in its own folder with notebooks or code.

## Tutorial areas

The tutorials are grouped by building block. Tool integration covers connecting agents to external tools and APIs. Data processing and RAG and knowledge management cover getting the right context to the model. Memory covers short-term and long-term agent memory. Deployment covers running agents as services, and a separate GPU deployment area covers hosting models yourself. Multi-agent coordination covers agents working together.

Security covers guardrails and protection against attacks such as prompt injection. Agent frameworks compares orchestration options. Model customization covers fine-tuning. Tracing and debugging covers observability so you can see what an agent did and why. Evaluation covers measuring agent quality. UI and frontend covers building interfaces for agents.

## How to use it

Treat it as a checklist for shipping. For each area, ask whether your agent has an answer: how it is deployed, where its memory lives, how you trace a bad answer, how you evaluate a change, and how you stop abuse. The Atlas gateway answers several of these: rate limits and budgets for abuse and cost control, provider failover for reliability, and OpenTelemetry plus Prometheus for tracing and metrics.

## Best for

Engineers who can already build a prototype agent and now need to make it reliable, observable, secure and deployable.
