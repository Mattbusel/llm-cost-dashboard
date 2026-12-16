# llm-cost-dashboard: Know what your agents spent before the invoice does.

[![crates.io](https://img.shields.io/crates/v/llm-cost-dashboard.svg)](https://crates.io/crates/llm-cost-dashboard) [![docs.rs](https://docs.rs/llm-cost-dashboard/badge.svg)](https://docs.rs/llm-cost-dashboard) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**The invoice tells you what happened. *Your logs tell you why.*** Provider billing pages are hours late and rolled up per key, with no idea which agent, feature or prompt spent it. Your logs already hold every token count. llm-cost-dashboard prices every call from them, offline, and shows today's spend, budgets, a month-end forecast and outlier calls in the terminal or as Prometheus metrics.

| **457** | **198** | **0** | **Dated** |
|---|---|---|---|
| [release downloads](https://github.com/Mattbusel/llm-cost-dashboard/releases) | [crates.io downloads](https://crates.io/crates/llm-cost-dashboard) | [proxies or SDKs in your request path](https://github.com/Mattbusel/llm-cost-dashboard) | [prices from the source-cited llm-prices table](https://crates.io/crates/llm-prices) |

```sh
cargo install --locked llm-cost-dashboard
```

NDJSON request logs · Claude Code transcripts · OpenAI usage exports · prompt caching and Batch API rates priced in

**Already done.**

- **Nothing in the request path.** It reads logs after the fact: no proxy, no SDK, no account.
- **Reads Claude Code transcripts.** See what a coding agent spent, by model and by day.
- **Month-end before month-end.** Budgets, a forecast and the outlier calls that drove it.

**Where this goes.**

- **Cost observability for agent fleets.** Built so every agent's spend is attributable, not a line on a monthly invoice.

> **llm-budget Pro:** Hard dollar caps shared across every process and teammate, enforced before the call is sent. [See llm-budget Pro](https://budget.tensorust.com)

Project site: https://mattbusel.github.io/llm-cost-dashboard/

## Install

```sh
cargo install --locked llm-cost-dashboard
```

## Use

```bash
llm-dash --demo
llm-dash --log-file requests.ndjson --budget 50
```

[Docs](https://docs.rs/llm-cost-dashboard) · [crates.io](https://crates.io/crates/llm-cost-dashboard) · [Releases](https://gitlab.com/mattbusel/llm-cost-dashboard/-/releases)

More: [docs/DETAILS.md](docs/DETAILS.md)

License: MIT