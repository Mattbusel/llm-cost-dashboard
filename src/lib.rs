#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc = include_str!("../README.md")]
//!
//! ## Where to start in the API
//!
//! - [`ingest::Ingester`]: log lines in, priced [`CostRecord`]s out.
//! - [`import`]: Claude Code transcripts and OpenAI usage CSV exports in, priced records out.
//! - [`cost::pricing`]: prices (from the `llm-prices` crate, then a built-in table), [`cost::pricing::cost_usage`], [`cost::pricing::load_prices_json`] and [`cost::pricing::set_price`].
//! - [`CostLedger`]: totals, per-model stats, exports.
//! - [`forecast::CostForecaster`]: hour, day, week and month projections.
//! - [`budget::hierarchy::OrgTree`]: org, team and project budgets.
//! - `api::router` / `api::prometheus_text` (feature `server`): HTTP and Prometheus.
//!
//! ## Modules
//!
//! - [`alerting`] - webhook-based alert delivery with cooldown deduplication
//! - [`allocation`] - team/project cost allocation with chargeback/showback workflows
//! - [`anomaly`] - rolling Z-score cost spike detector
//! - `api` - optional Axum HTTP API server and Prometheus endpoint (feature `server`)
//! - [`budget`] - hard budget enforcement, soft alert thresholds, and org→team→project hierarchy ([`budget::hierarchy::OrgTree`])
//! - [`comparison`] - multi-provider side-by-side cost comparison and monthly projections ([`comparison::ProviderComparison`])
//! - [`cost`] - per-request cost records and the append-only ledger
//! - [`cost::pricing`] - static pricing table and cost computation helpers
//! - [`error`] - unified error type
//! - [`export`] - CSV and JSON cost data export (file-based and in-memory)
//! - [`forecast`] - OLS regression and Holt-Winters exponential smoothing cost forecaster
//! - [`import`] - Claude Code transcript and OpenAI usage CSV importers
//! - [`log`] - newline-delimited JSON log ingestion with header-based provider detection
//! - [`org`] - multi-tenant organization -> team -> project hierarchy with spend tracking
//! - [`recommendations`] - model recommendation engine with projected monthly savings
//! - [`scheduler`] - cron-based automated export scheduling
//! - [`session`] - per-session budget and cost tracking
//! - [`tagging`] - FinOps cost attribution via structured tag rules and tag-aggregated ledger
//! - [`tags`] - lightweight key=value cost attribution tags with top-N spend queries
//! - [`trace`] - lightweight distributed tracing
//! - [`trends`] - daily time-series aggregation, moving averages, period-over-period comparison, and ASCII sparklines
//! - `ui` - ratatui TUI application state and event loop (feature `tui`)
//! - [`validator`] - API key validation for Anthropic, OpenAI, and Google
//! - [`webhook`] - Slack / generic webhook alerts on budget threshold
//!
//! ## Related Projects
//!
//! - [Reddit-Options-Trader-ROT](https://gitlab.com/mattbusel/Reddit-Options-Trader-ROT)
//! - [tokio-prompt-orchestrator](https://gitlab.com/mattbusel/tokio-prompt-orchestrator)

pub mod alerting;
pub mod alerts;
pub mod allocation;
pub mod anomaly;
#[cfg(feature = "server")]
#[cfg_attr(docsrs, doc(cfg(feature = "server")))]
pub mod api;
pub mod budget;
pub mod carbon;
pub mod clustering;
pub mod comparison;
pub mod cost;
pub mod diff;
pub mod error;
pub mod export;
pub mod forecast;
pub mod import;
pub mod ingest;
pub mod interop;
pub mod log;
pub mod model_compare;
pub mod org;
pub mod prediction;
pub mod quota;
pub mod recommendations;
pub mod replay;
pub mod report;
pub mod scheduler;
pub mod session;
pub mod sla;
pub mod tagging;
pub mod tags;
pub mod tail;
pub mod tenant;
pub mod trace;
pub mod trend;
pub mod trends;
#[cfg(feature = "tui")]
#[cfg_attr(docsrs, doc(cfg(feature = "tui")))]
pub mod ui;
pub mod validator;
pub mod webhook;

pub use alerts::{Alert, AlertChannel, AlertEngine, AlertRule, AlertSummary, AlertWindow};
pub use allocation::{
    teams_tab_rows, AllocationBucket, AllocationLedger, AllocationReport, AllocationRule,
    AllocationTag, BudgetHierarchy, CostAllocation, CostAllocator, Environment, ProjectBudget,
    TeamBudget, TeamUsage,
};
pub use anomaly::{AnomalyConfig, AnomalyDetector, AnomalyReport, AnomalyResult};
pub use budget::planner::{
    AllocationStatus, BudgetAllocation, BudgetForecast, BudgetPeriod, BudgetPlan, BudgetPlanner,
};
pub use budget::{
    BudgetAlert, BudgetEnvelope, OrgSummary, OrgTree, ProjectConfig, ProjectSummary, TeamConfig,
    TeamSummary,
};
pub use comparison::{CostProjection, ProviderComparison, WorkloadProfile};
pub use cost::{CacheBreakdown, CostLedger, CostRecord, ModelStats};
pub use error::DashboardError;
pub use export::{CostExporter, ExportFormat};
pub use forecast::{
    CostForecaster, DoubleEsModel, EsCostForecaster, ForecastMethod, ForecastResult,
    HoltWintersForecast, HoltWintersModel, SimpleEsModel, SpendForecaster, Trend,
};
pub use log::{LogEntry, RequestLog};
pub use org::{Organization, Project, Team};
pub use tags::{TagIndex, TaggedRecord, Tags};
pub use tenant::{Tenant, TenantIsolator, TenantLedger, TenantReport};
pub use trace::{SpanStore, TraceSpan};
pub use trends::{DailySpend, TrendAnalyzer, TrendReport};
#[cfg(feature = "tui")]
pub use ui::App;
pub use validator::{
    AnthropicValidator, GoogleValidator, MultiValidator, OpenAiValidator, ValidationResult,
};
pub use webhook::{WebhookConfig, WebhookFormat};
pub mod aggregator;
pub mod alert_manager;
pub mod alert_rules;
pub mod anomaly_detector;
pub mod audit_logger;
pub mod benchmark;
pub mod benchmark_runner;
pub mod billing;
pub mod budget_controller;
pub mod budget_planner;
pub mod capacity;
pub mod capacity_planner;
pub mod chargeback;
pub mod cohort_analyzer;
pub mod cost_allocation;
pub mod cost_allocator_v2;
pub mod cost_attribution;
pub mod cost_forecast;
pub mod cost_governance;
pub mod cost_optimizer;
pub mod cost_predictor;
pub mod dashboard_metrics;
pub mod efficiency_analyzer;
pub mod experiment_tracker;
pub mod integration_webhooks;
pub mod invoice_generator;
pub mod model_lifecycle;
pub mod model_registry;
pub mod multi_tenant;
pub mod notification;
pub mod price_tracker;
pub mod pricing_engine;
pub mod resource_quota;
pub mod roi_calculator;
pub mod savings_calculator;
pub mod session_cost;
pub mod sla_monitor;
pub mod token_optimizer;
pub mod trend_analyzer;
pub mod usage_limiter;
pub mod usage_report;
pub mod usage_reporter;
pub mod visualization;
pub mod webhook_dispatch;
