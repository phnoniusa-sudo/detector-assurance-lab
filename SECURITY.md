# Security policy

## Scope of this project

detector-assurance-lab is an **offline, defensive lab**. By design it:

- uses only synthetic, seeded data; no real authentication logs, users, IPs or organisations;
- never opens network connections, reads credentials or touches a real model or dataset;
- implements label-flip poisoning only as a measurement utility on an in-memory synthetic
  copy, so the promotion gate can be shown to catch it. There is no capability to modify an
  external training pipeline;
- ships illustrative default thresholds. Tuned thresholds, segment floors, targeted poisoning
  scenarios and the scoring rubric are kept in a private repository and are never published.

## Reporting a vulnerability

Please use GitHub's **private vulnerability reporting** on this repository
(Security tab -> "Report a vulnerability"). Do not open a public issue for security
problems. This is a personal project maintained on a best-effort basis.

Useful reports include: a way to make the gate PROMOTE when a required metric is missing,
a temporal split that silently leaks future events into training, or a poisoned candidate
that replaces the known-good artifact without a passing gate result.

## Supported versions

Only the latest release on `main` receives fixes.
