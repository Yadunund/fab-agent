# Security

fab-agent can start machines that heat and move. Please report anything that could start a job without approval, get a job
past the safety checks, or expose printer credentials. Use GitHub's private reporting: **Security > Report a vulnerability**.
Do not open a public issue for it.

What to know when you run it:

- The design agent's CAD code runs on your computer with your rights.
- `printers.toml` holds access codes and passwords. Git ignores it; keep it that way.
- Anyone who can open the review page can approve a job. It listens on your computer only unless you say otherwise, and
  `serve --view-only` refuses approvals.
