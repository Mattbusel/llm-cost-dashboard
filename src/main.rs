//! # llm-dash
//!
//! Binary entry point for the LLM cost dashboard.
//!
//! Run `llm-dash --help` for usage.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use clap::{CommandFactory, Parser};
use llm_cost_dashboard::export::{export_csv, export_json};
use llm_cost_dashboard::ui::{self, App};
use llm_cost_dashboard::webhook::{WebhookConfig, WebhookFormat};
use tracing::{error, info, warn};

#[derive(Parser)]
#[command(
    name = "llm-dash",
    about = "See what your LLM calls cost: a live terminal dashboard plus one-shot cost reports",
    long_about = "See what your LLM calls cost: a live terminal dashboard plus one-shot cost reports.

Feed it a newline-delimited JSON log of your model calls (model, input_tokens,
output_tokens, optional latency_ms and timestamp) and it prices every request from a
price table (the llm-prices crate for Anthropic, OpenAI, Gemini and
DeepSeek, plus a built-in table for other providers). Claude Code transcripts
(--claude-code) and OpenAI usage CSV exports (--openai-usage-csv) load directly.
Saved OpenAI or Anthropic responses work too: token counts are read from
prompt_tokens/completion_tokens or a nested usage object.",
    after_help = "Examples:
  llm-dash --demo                                  try the dashboard with sample traffic
  llm-dash --log-file requests.ndjson --budget 50  watch your own log live
  llm-dash --demo --compare                        rank every model by monthly cost
  llm-dash --demo --forecast                       project the next hour, day, week, month
  llm-dash --log-file requests.ndjson --diff 2026-09-01 2026-09-02
  llm-dash --claude-code --forecast                what Claude Code would cost on the API
  llm-dash --openai-usage-csv usage.csv --compare  price an OpenAI usage export
  llm-dash --claude-code --report daily            Claude Code spend per day (or monthly,
                                                   session, model; add --json)

Log line format:
  {\"model\":\"gpt-4o-mini\",\"input_tokens\":512,\"output_tokens\":256,\"latency_ms\":340}

Spend too high? --report model shows which models cost the most. To pick the
cheapest model that keeps answer quality per prompt, route through
tokio-prompt-orchestrator with \"model\": \"tensorust/auto\" or call the
Tensorust spend router directly: https://router.tensorust.com
(router key: https://router.tensorust.com/api/checkout?plan=pro&channel=llm-cost-dashboard)

Docs: https://docs.rs/llm-cost-dashboard\nSource: https://github.com/Mattbusel/llm-cost-dashboard",
    version,
    author
)]
struct Cli {
    /// Monthly budget limit in USD
    #[arg(long, default_value = "10.0")]
    budget: f64,

    /// JSON log file to load and then tail for live data (newline-delimited JSON).
    ///
    /// Each line needs model, input_tokens and output_tokens (or
    /// prompt_tokens/completion_tokens, or a nested "usage" object), and may
    /// carry latency_ms and a "timestamp" (RFC 3339 or Unix seconds). Lines without one
    /// are dated when they are read. In the dashboard, lines appended to the
    /// file after start-up show up live.
    #[arg(long)]
    log_file: Option<PathBuf>,

    /// Load Claude Code session transcripts and price every request at API
    /// list prices, prompt-cache reads and writes included.
    ///
    /// With no DIR, reads $CLAUDE_CONFIG_DIR/projects, or ~/.claude/projects.
    /// Each session's records are tagged with its session id.
    #[arg(long, value_name = "DIR", num_args = 0..=1)]
    claude_code: Option<Option<PathBuf>>,

    /// Load an OpenAI usage CSV export: one row per usage bucket with model,
    /// input_tokens, output_tokens and optionally input_cached_tokens,
    /// num_model_requests, batch, service_tier and start_time (the Usage
    /// API's field names). Flex rows bill at Batch API prices; priority rows
    /// bill at standard prices, which understates them.
    #[arg(long, value_name = "FILE")]
    openai_usage_csv: Option<PathBuf>,

    /// Start with demo data pre-loaded
    #[arg(long)]
    demo: bool,

    /// Start an HTTP API server on the given port alongside the TUI.
    ///
    /// Exposes:
    ///   GET /api/summary      – JSON cost summary
    ///   GET /api/export.json  – full ledger as JSON download
    ///   GET /api/export.csv   – full ledger as CSV download
    #[arg(long, value_name = "PORT")]
    serve: Option<u16>,

    /// Address for --serve to listen on. The default only accepts
    /// connections from this machine; use 0.0.0.0 to allow others.
    #[arg(long, value_name = "IP", default_value = "127.0.0.1")]
    bind: std::net::IpAddr,

    /// Load extra or corrected model prices from a JSON file before pricing
    /// anything: LiteLLM's model_prices_and_context_window.json, or
    /// {"model": {"input_usd_per_1m": 0.5, "output_usd_per_1m": 1.5}}.
    #[arg(long, value_name = "FILE")]
    prices: Option<PathBuf>,

    /// Print a shell completion script (bash, zsh, fish, powershell, elvish) and exit.
    #[arg(long, value_name = "SHELL")]
    completions: Option<clap_complete::Shell>,

    /// Slack or generic webhook URL to POST budget alerts to.
    ///
    /// May be specified multiple times for multiple destinations.
    #[arg(long, value_name = "URL")]
    webhook_url: Vec<String>,

    /// USD threshold at which webhook alerts fire (default: 80% of --budget).
    #[arg(long, value_name = "USD")]
    webhook_threshold: Option<f64>,

    /// Webhook payload format: "slack" or "generic" (default: generic).
    #[arg(long, default_value = "generic", value_name = "FORMAT")]
    webhook_format: String,

    /// Export all records to a CSV file at PATH then exit (no TUI).
    ///
    /// If `--log-file` or `--demo` is also given, data is loaded first.
    ///
    /// Example: `llm-dash --log-file requests.ndjson --export-csv costs.csv`
    #[arg(long, value_name = "PATH")]
    export_csv: Option<PathBuf>,

    /// Export all records to a JSON file at PATH then exit (no TUI).
    ///
    /// If `--log-file` or `--demo` is also given, data is loaded first.
    ///
    /// Example: `llm-dash --log-file requests.ndjson --export-json costs.json`
    #[arg(long, value_name = "PATH")]
    export_json: Option<PathBuf>,

    /// Export tagged requests using the new Exporter engine.
    ///
    /// Supported formats: csv, json, jsonl, markdown.
    ///
    /// Example: `llm-dash --demo --export json --out costs.json`
    #[arg(long, value_name = "FORMAT")]
    export: Option<String>,

    /// Output file path for `--export`. Defaults to stdout if omitted.
    #[arg(long, value_name = "FILE")]
    out: Option<PathBuf>,

    /// Tag all ingested log entries with a session name.
    ///
    /// When set, every [`CostRecord`][llm_cost_dashboard::CostRecord] created
    /// during this run will have its `session_id` field set to SESSION_NAME.
    /// This enables session-level cost aggregation and per-session budget
    /// tracking in the session panel.
    ///
    /// Example: `llm-dash --session experiment-v2 --log-file requests.ndjson`
    #[arg(long, value_name = "SESSION_NAME")]
    session: Option<String>,

    /// Print a spend report and exit (no TUI): daily, monthly, session or model.
    ///
    /// One row per UTC day, UTC month, session id or model, with requests,
    /// input, output, cache-read and cache-write tokens and the cost in USD,
    /// then a total row. Combine with --claude-code, --log-file or
    /// --openai-usage-csv; add --json for machine-readable output.
    ///
    /// Example: `llm-dash --claude-code --report daily --since 2026-12-01`
    #[arg(long, value_name = "PERIOD")]
    report: Option<llm_cost_dashboard::report::ReportPeriod>,

    /// With --report: only count records on or after this UTC date (YYYY-MM-DD).
    #[arg(long, value_name = "DATE", requires = "report")]
    since: Option<chrono::NaiveDate>,

    /// With --report: only count records on or before this UTC date (YYYY-MM-DD).
    #[arg(long, value_name = "DATE", requires = "report")]
    until: Option<chrono::NaiveDate>,

    /// With --report: print the report as JSON instead of a table.
    #[arg(long, requires = "report")]
    json: bool,

    /// Show multi-provider cost comparison: rank all models by monthly cost for the
    /// given workload and exit (no TUI).
    ///
    /// The workload is derived from the loaded log data when `--log-file` or
    /// `--demo` is given, or from `--workload-rph` when no log data is present.
    ///
    /// Example: `llm-dash --demo --compare`
    #[arg(long)]
    compare: bool,

    /// Requests per hour for multi-provider cost comparison projections.
    ///
    /// Only used when `--compare` is set and no log data is available.
    /// Default: 1000 requests / hour.
    #[arg(long, value_name = "N", default_value = "1000")]
    workload_rph: u64,

    /// Print a Holt-Winters cost forecast and exit (no TUI).
    ///
    /// Requires at least 3 observations from the loaded log file or demo data.
    /// Projects spend over the next hour, day, week, and month.
    ///
    /// Example: `llm-dash --log-file requests.ndjson --forecast`
    #[arg(long)]
    forecast: bool,

    /// Check budget alert rules from a TOML file once against the loaded data,
    /// then start the dashboard.
    ///
    /// The TOML file must contain an array of `[[rules]]` tables, each with
    /// the fields: `name`, `threshold_usd`, `window` ("daily"|"weekly"|"monthly"),
    /// and `cooldown_secs`.
    ///
    /// Example: `llm-dash --demo --alerts rules.toml`
    #[arg(long, value_name = "RULES_TOML")]
    alerts: Option<std::path::PathBuf>,

    /// Print a cost anomaly report for the current ledger and exit (no TUI).
    ///
    /// Runs the Welford Z-score detector over all loaded records and prints
    /// any detected anomalies with their Z-scores.
    ///
    /// Example: `llm-dash --demo --anomaly`
    #[arg(long)]
    anomaly: bool,

    /// Compare costs between two named time periods and exit (no TUI).
    ///
    /// Accepts exactly two period labels.  Each label must correspond to a
    /// suffix of a record's timestamp formatted as `YYYY-MM-DD`.  The
    /// baseline is the first argument and the current period the second.
    ///
    /// The comparison is performed over the loaded log file or demo data.
    /// Records whose date string starts with the given prefix are bucketed
    /// into that period, so `2024-01` selects a whole month.  Dates come from
    /// each log line's "timestamp" field.
    ///
    /// Example: `llm-dash --demo --diff 2024-01-01 2024-01-08`
    #[arg(long, value_name = "PERIOD", num_args = 2)]
    diff: Option<Vec<String>>,
}

fn main() {
    let cli = Cli::parse();

    if let Some(shell) = cli.completions {
        clap_complete::generate(
            shell,
            &mut Cli::command(),
            "llm-dash",
            &mut std::io::stdout(),
        );
        return;
    }

    if let Some(path) = &cli.prices {
        let loaded = std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|t| {
                llm_cost_dashboard::cost::pricing::load_prices_json(&t).map_err(|e| e.to_string())
            });
        match loaded {
            Ok(n) => eprintln!("Loaded prices for {n} models from {}", path.display()),
            Err(e) => {
                eprintln!("Error reading price file {}: {e}", path.display());
                std::process::exit(1);
            }
        }
    }

    // Logs go to stderr; RUST_LOG controls verbosity. Without RUST_LOG the
    // one-shot reports print warnings only, and the dashboard prints nothing,
    // because stderr lines would be drawn over the TUI.
    let runs_tui = cli.export_csv.is_none()
        && cli.export_json.is_none()
        && cli.export.is_none()
        && !cli.compare
        && !cli.forecast
        && !cli.anomaly
        && cli.report.is_none()
        && cli.diff.is_none();
    let default_filter = if runs_tui { "off" } else { "warn" };
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_filter)),
        )
        .with_writer(std::io::stderr)
        .with_ansi(std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()))
        .init();
    info!(
        budget_usd = cli.budget,
        demo = cli.demo,
        serve = ?cli.serve,
        session = ?cli.session,
        "llm-dash starting"
    );

    let mut app = App::new(cli.budget);

    // Attach the session name to the App so all ingested records are tagged.
    if let Some(ref session_name) = cli.session {
        info!(session = %session_name, "session tracking active");
        app.set_session(session_name.clone());
    }

    // Register webhook configurations.
    let webhook_threshold = cli.webhook_threshold.unwrap_or(cli.budget * 0.80);
    let webhook_format = if cli.webhook_format.eq_ignore_ascii_case("slack") {
        WebhookFormat::Slack
    } else {
        WebhookFormat::Generic
    };
    for url in cli.webhook_url {
        info!(url = %url, threshold_usd = webhook_threshold, "registering webhook");
        app.add_webhook(WebhookConfig {
            url,
            format: webhook_format.clone(),
            threshold_usd: webhook_threshold,
        });
    }

    let warn_unpriced = |app: &App| {
        let mut unknown: Vec<&str> = app
            .ledger
            .records()
            .iter()
            .map(|r| r.model.as_str())
            .filter(|m| llm_cost_dashboard::cost::pricing::lookup_known(m).is_none())
            .collect();
        unknown.sort_unstable();
        unknown.dedup();
        if !unknown.is_empty() {
            let (i, o) = llm_cost_dashboard::cost::pricing::FALLBACK_PRICING;
            eprintln!(
                "Note: {} model(s) are not in the price table and were priced at a guessed ${i} / ${o} per million tokens: {}. Add real prices with --prices FILE.",
                unknown.len(),
                unknown.join(", ")
            );
        }
    };

    if cli.demo {
        info!("loading demo data");
        app.load_demo_data();
    }

    let mut tail_offset = 0u64;
    if let Some(path) = &cli.log_file {
        info!(path = %path.display(), "loading log file");
        match llm_cost_dashboard::tail::read_complete_lines(path) {
            Ok((lines, offset)) => {
                tail_offset = offset;
                let mut ok = 0usize;
                let mut bad = 0usize;
                for line in &lines {
                    match app.ingest_line(line) {
                        Ok(()) => ok += 1,
                        Err(e) => {
                            warn!(error = %e, "skipping malformed log line");
                            bad += 1;
                        }
                    }
                }
                info!(ok, bad, "log file ingestion complete");
            }
            Err(e) => {
                error!(path = %path.display(), error = %e, "failed to read log file");
                eprintln!("Error reading log file {}: {e}", path.display());
                std::process::exit(1);
            }
        }
    }

    if let Some(dir) = &cli.claude_code {
        let dir = match dir
            .clone()
            .or_else(llm_cost_dashboard::import::claude_code_projects_dir)
        {
            Some(d) => d,
            None => {
                eprintln!(
                    "No home directory found; pass the transcript directory: --claude-code DIR"
                );
                std::process::exit(1);
            }
        };
        match llm_cost_dashboard::import::claude_code(&dir) {
            Ok(report) => {
                eprintln!(
                    "Claude Code: {} requests from {} transcripts in {} (${:.2} at API list prices, {} unreadable)",
                    report.ledger.len(),
                    report.files.len(),
                    dir.display(),
                    report.ledger.total_usd(),
                    report.stats.rejected
                );
                for rec in report.ledger.records() {
                    app.record(rec.clone());
                }
            }
            Err(e) => {
                eprintln!(
                    "Error reading Claude Code transcripts in {}: {e}",
                    dir.display()
                );
                std::process::exit(1);
            }
        }
    }

    if let Some(path) = &cli.openai_usage_csv {
        match llm_cost_dashboard::import::openai_usage_csv_file(path) {
            Ok(report) => {
                eprintln!(
                    "OpenAI usage CSV: {} rows ({} requests, ${:.2}) from {} ({} rejected)",
                    report.ledger.len(),
                    report.requests,
                    report.ledger.total_usd(),
                    path.display(),
                    report.stats.rejected
                );
                for rec in report.ledger.records() {
                    app.record(rec.clone());
                }
            }
            Err(e) => {
                eprintln!("Error reading OpenAI usage CSV {}: {e}", path.display());
                std::process::exit(1);
            }
        }
    }

    if !runs_tui {
        warn_unpriced(&app);
    }

    // Handle --export-csv: write CSV to the given path and exit (no TUI).
    if let Some(ref path) = cli.export_csv {
        info!(path = %path.display(), "exporting CSV and exiting");
        match export_csv(&app.ledger, path) {
            Ok(()) => {
                println!(
                    "Exported {} records to {}",
                    app.ledger.len(),
                    path.display()
                );
                return;
            }
            Err(e) => {
                error!(error = %e, "CSV export failed");
                eprintln!("Export error: {e}");
                std::process::exit(1);
            }
        }
    }

    // Handle --export-json: write JSON to the given path and exit (no TUI).
    if let Some(ref path) = cli.export_json {
        info!(path = %path.display(), "exporting JSON and exiting");
        match export_json(&app.ledger, path) {
            Ok(()) => {
                println!(
                    "Exported {} records to {}",
                    app.ledger.len(),
                    path.display()
                );
                return;
            }
            Err(e) => {
                error!(error = %e, "JSON export failed");
                eprintln!("Export error: {e}");
                std::process::exit(1);
            }
        }
    }

    // Handle --export / --out: export using the new Exporter engine.
    if let Some(ref format_str) = cli.export {
        use llm_cost_dashboard::export::{ExportError, ExportFormat, Exporter};
        use llm_cost_dashboard::tagging::{CostTag, TaggedRequest};

        let fmt = match format_str.to_lowercase().as_str() {
            "csv" => ExportFormat::Csv,
            "json" => ExportFormat::Json,
            "jsonl" => ExportFormat::Jsonl,
            "markdown" | "md" => ExportFormat::Markdown,
            other => {
                eprintln!("Unknown export format: {other}. Use csv, json, jsonl, or markdown.");
                std::process::exit(1);
            }
        };

        // Convert ledger records into TaggedRequest slice.
        let tagged: Vec<TaggedRequest> = app
            .ledger
            .records()
            .iter()
            .map(|r| {
                let mut tags = Vec::new();
                if let Some(ref sid) = r.session_id {
                    tags.push(CostTag::new("session", sid.clone()));
                }
                tags.push(CostTag::new("provider", r.provider.clone()));
                TaggedRequest {
                    request_id: 0,
                    model_id: r.model.clone(),
                    cost_usd: r.total_cost_usd,
                    tokens_in: r.input_tokens as u32,
                    tokens_out: r.output_tokens as u32,
                    tags,
                    timestamp: r.timestamp,
                }
            })
            .collect();

        let result: Result<(), ExportError> = if let Some(ref out_path) = cli.out {
            let mut file = match std::fs::File::create(out_path) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("Cannot create output file {}: {e}", out_path.display());
                    std::process::exit(1);
                }
            };
            Exporter::export(&tagged, fmt, &mut file)
        } else {
            let stdout = std::io::stdout();
            let mut lock = stdout.lock();
            Exporter::export(&tagged, fmt, &mut lock)
        };

        match result {
            Ok(()) => {
                if let Some(ref out_path) = cli.out {
                    println!(
                        "Exported {} records to {}",
                        tagged.len(),
                        out_path.display()
                    );
                }
                return;
            }
            Err(e) => {
                eprintln!("Export error: {e}");
                std::process::exit(1);
            }
        }
    }

    // Handle --report: print a daily / monthly / session / model table and exit.
    if let Some(period) = cli.report {
        use llm_cost_dashboard::report::{build_report, render_table};
        let report = build_report(app.ledger.records(), period, cli.since, cli.until);
        if cli.json {
            match serde_json::to_string_pretty(&report) {
                Ok(s) => println!("{s}"),
                Err(e) => {
                    eprintln!("Error serialising report: {e}");
                    std::process::exit(1);
                }
            }
        } else {
            print!("{}", render_table(&report));
        }
        return;
    }

    // Handle --compare: print multi-provider cost comparison and exit.
    if cli.compare {
        use llm_cost_dashboard::comparison::{ProviderComparison, WorkloadProfile};

        let profile = WorkloadProfile::from_ledger(&app.ledger).unwrap_or_else(|| {
            info!(
                rph = cli.workload_rph,
                "deriving workload profile from --workload-rph"
            );
            WorkloadProfile::from_rph(cli.workload_rph)
        });

        info!(
            avg_input = profile.avg_input_tokens,
            avg_output = profile.avg_output_tokens,
            requests_per_day = profile.requests_per_day,
            "computing provider comparison"
        );

        let cmp = ProviderComparison::compute(&profile);

        println!(
            "\nMulti-Provider Cost Comparison  ({} models, {}/day requests, {}in/{}out avg tokens)\n",
            cmp.model_count(),
            profile.requests_per_day,
            profile.avg_input_tokens,
            profile.avg_output_tokens,
        );
        println!(
            "  {:<45}  {:>12}  {:>10}  {:>15}  Provider",
            "Model", "Monthly USD", "Daily USD", "Per-1k-req USD"
        );
        println!("  {}", "-".repeat(100));
        for proj in cmp.ranked() {
            println!(
                "  {:<45}  {:>12.4}  {:>10.4}  {:>15.4}  {}",
                proj.model,
                proj.monthly_cost_usd,
                proj.daily_cost_usd,
                proj.cost_per_1k_requests,
                proj.provider,
            );
        }
        println!(
            "\nCheapest: {} (${:.4}/mo)  |  Most expensive: {} (${:.4}/mo)  |  Spread: {:.0}x",
            cmp.cheapest().model,
            cmp.cheapest().monthly_cost_usd,
            cmp.most_expensive().model,
            cmp.most_expensive().monthly_cost_usd,
            cmp.cost_spread_ratio(),
        );
        return;
    }

    // Handle --forecast: print Holt-Winters forecast and exit.
    if cli.forecast {
        use llm_cost_dashboard::forecast::CostForecaster;

        let mut records: Vec<_> = app.ledger.records().to_vec();
        if records.len() < 3 {
            eprintln!(
                "Error: --forecast requires at least 3 cost records (have {}). \
                 Use --log-file or --demo to load data first.",
                records.len()
            );
            std::process::exit(1);
        }
        records.sort_by_key(|r| r.timestamp);

        let mut forecaster = CostForecaster::new();
        let mut cumulative = 0.0_f64;
        for record in &records {
            cumulative += record.total_cost_usd;
            let ts = record.timestamp.timestamp_millis() as f64 / 1000.0;
            forecaster.record(ts, cumulative);
        }

        match forecaster.forecast(Some(cli.budget)) {
            Some(hw) => {
                println!(
                    "\nHolt-Winters Cost Forecast (based on {} records)\n",
                    records.len()
                );
                println!("  Next hour:  ${:.6}", hw.next_hour_usd);
                println!("  Next day:   ${:.4}", hw.next_day_usd);
                println!("  Next week:  ${:.2}", hw.next_week_usd);
                println!("  Next month: ${:.2}", hw.next_month_usd);
                println!(
                    "\n  80% CI (next hour): [${:.6}, ${:.6}]",
                    hw.confidence_interval.0, hw.confidence_interval.1
                );
                if hw.budget_warning {
                    eprintln!(
                        "\n  WARNING: forecasted monthly spend (${:.2}) exceeds 80% of \
                         budget (${:.2})!",
                        hw.next_month_usd, cli.budget
                    );
                } else {
                    println!(
                        "  Budget status: OK (monthly forecast ${:.2} < 80% of ${:.2} budget)",
                        hw.next_month_usd, cli.budget
                    );
                }
            }
            None => {
                eprintln!(
                    "Error: a forecast needs at least 3 distinct request times, but these \
                     records do not span enough time. Add a \"timestamp\" field (RFC 3339 or \
                     Unix seconds) to each log line; lines without one are all dated at load time."
                );
                std::process::exit(1);
            }
        }
        return;
    }

    // Handle --anomaly: print anomaly report for current ledger and exit.
    if cli.anomaly {
        use llm_cost_dashboard::anomaly::{AnomalyConfig, AnomalyDetector};

        let records = app.ledger.records();
        if records.len() < 3 {
            eprintln!(
                "Error: --anomaly requires at least 3 cost records (have {}). \
                 Use --log-file or --demo to load data first.",
                records.len()
            );
            std::process::exit(1);
        }

        let mut detector = AnomalyDetector::new(AnomalyConfig {
            window_size: 30,
            z_threshold: 3.0,
            min_samples: 5,
        });

        let observations: Vec<_> = records
            .iter()
            .map(|r| (r.timestamp, r.total_cost_usd))
            .collect();
        let report = detector.analyze(&observations);

        println!(
            "\nCost Anomaly Report (based on {} records)\n",
            records.len()
        );
        println!("  Anomaly rate: {:.1}%", report.anomaly_rate * 100.0);
        println!("  Max Z-score:  {:.2}", report.max_z_score);
        println!("  Anomalies detected: {}", report.anomalies.len());

        if !report.anomalies.is_empty() {
            println!(
                "\n  {:<30}  {:>10}  {:>10}  {:>10}  {:>10}",
                "Timestamp", "Cost USD", "Mean USD", "Stddev", "Z-score"
            );
            println!("  {}", "-".repeat(80));
            for (ts, r) in &report.anomalies {
                println!(
                    "  {:<30}  {:>10.6}  {:>10.6}  {:>10.6}  {:>10.2}",
                    ts.to_rfc3339(),
                    r.current_usd,
                    r.mean_usd,
                    r.stddev_usd,
                    r.z_score,
                );
            }
        } else {
            println!("\n  No anomalies detected.");
        }
        return;
    }

    // Handle --diff: compare two time-period cost snapshots and exit.
    if let Some(ref periods) = cli.diff {
        use llm_cost_dashboard::diff::{CostDiff, PeriodSnapshot};

        let period1 = periods[0].trim().to_string();
        let period2 = periods[1].trim().to_string();

        // Build snapshots by partitioning records whose date prefix matches.
        let records = app.ledger.records();

        let build_snapshot = |label: &str| -> PeriodSnapshot {
            let mut total = 0.0_f64;
            let mut by_model: std::collections::HashMap<String, f64> =
                std::collections::HashMap::new();
            let mut request_count = 0u64;
            for r in records {
                let date_str = r.timestamp.format("%Y-%m-%d").to_string();
                if date_str.starts_with(label) {
                    total += r.total_cost_usd;
                    *by_model.entry(r.model.clone()).or_default() += r.total_cost_usd;
                    request_count += 1;
                }
            }
            PeriodSnapshot {
                period: label.to_string(),
                total_cost_usd: total,
                by_model,
                request_count,
            }
        };

        let baseline = build_snapshot(&period1);
        let current = build_snapshot(&period2);

        for snap in [&baseline, &current] {
            if snap.request_count == 0 {
                let mut dates: Vec<String> = records
                    .iter()
                    .map(|r| r.timestamp.format("%Y-%m-%d").to_string())
                    .collect();
                dates.sort();
                dates.dedup();
                eprintln!(
                    "Note: no records fall in period {:?}. Dates present in the data: {}. \
                     Log lines without a \"timestamp\" field are dated when they are read.",
                    snap.period,
                    if dates.is_empty() {
                        "none".to_string()
                    } else {
                        dates.join(", ")
                    }
                );
            }
        }

        let report = CostDiff::compare(&baseline, &current);
        println!("{}", report.render_markdown());
        return;
    }

    // Handle --alerts: load rules from TOML and start a background check loop.
    if let Some(ref alerts_path) = cli.alerts {
        use llm_cost_dashboard::alerts::{AlertChannel, AlertEngine, AlertRule, AlertWindow};
        use std::time::Duration;

        #[derive(serde::Deserialize)]
        struct RuleToml {
            name: String,
            threshold_usd: f64,
            window: String,
            cooldown_secs: u64,
        }

        #[derive(serde::Deserialize)]
        struct RulesFile {
            rules: Vec<RuleToml>,
        }

        info!(path = %alerts_path.display(), "loading alert rules from TOML");
        let content = match std::fs::read_to_string(alerts_path) {
            Ok(c) => c,
            Err(e) => {
                error!(error = %e, "failed to read alert rules file");
                eprintln!("Error reading alert rules: {e}");
                std::process::exit(1);
            }
        };

        let rules_file: RulesFile = match toml::from_str(&content) {
            Ok(r) => r,
            Err(e) => {
                error!(error = %e, "failed to parse alert rules TOML");
                eprintln!("Error parsing alert rules TOML: {e}");
                std::process::exit(1);
            }
        };

        let rules: Vec<AlertRule> = rules_file
            .rules
            .into_iter()
            .map(|r| {
                let window = match r.window.to_lowercase().as_str() {
                    "daily" => AlertWindow::Daily,
                    "weekly" => AlertWindow::Weekly,
                    "monthly" => AlertWindow::Monthly,
                    other => {
                        warn!(window = %other, "unknown window type, defaulting to Daily");
                        AlertWindow::Daily
                    }
                };
                AlertRule {
                    name: r.name,
                    threshold_usd: r.threshold_usd,
                    window,
                    channel: AlertChannel::Log,
                    cooldown: Duration::from_secs(r.cooldown_secs),
                }
            })
            .collect();

        info!(count = rules.len(), "alert rules loaded");

        let mut engine = AlertEngine::new(rules);

        // Do an immediate check against the current ledger.
        let alerts = engine.check(&app.ledger);
        info!(fired = alerts.len(), "initial alert check complete");
        for a in &alerts {
            println!("ALERT: {}", a.message);
        }

        let summary = engine.summary();
        println!(
            "\nAlert summary: {} fired, {} suppressed by cooldown, {} rules configured",
            summary.fired_total, summary.suppressed_by_cooldown, summary.rules_count
        );

        // Note: in a long-running mode the caller would integrate this check
        // into the TUI event loop. For now we just run one check and fall
        // through to the TUI.
        info!("alert check complete; continuing to TUI");
    }

    // If --serve was requested, wrap the ledger in Arc<Mutex<>> and spawn the
    // HTTP server as a background Tokio task, then run the TUI on the main thread.
    if let Some(port) = cli.serve {
        info!(port, "starting HTTP API server alongside TUI");
        // Share the ledger between the HTTP server and the TUI.
        // We clone the existing ledger data into a shared structure.
        let shared_ledger = {
            // Temporarily take the ledger out of `app` by rebuilding it from
            // existing records. We can't move out of `app` while it owns the
            // ledger, so we swap in a fresh one and rebuild the shared copy.
            let mut fresh_ledger = llm_cost_dashboard::cost::CostLedger::new();
            for r in app.ledger.records() {
                let _ = fresh_ledger.add(r.clone());
            }
            Arc::new(Mutex::new(fresh_ledger))
        };

        let ledger_for_api = Arc::clone(&shared_ledger);
        let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
        rt.spawn(async move {
            if let Err(e) = llm_cost_dashboard::api::serve_on(
                ledger_for_api,
                std::net::SocketAddr::new(cli.bind, port),
            )
            .await
            {
                error!(error = %e, "HTTP API server error");
            }
        });

        info!("starting TUI event loop (--serve mode)");
        if let Err(e) = ui::run_with_feed(
            app,
            tail_feed(&cli.log_file, tail_offset)
                .map(|rx| llm_cost_dashboard::api::mirror_feed(rx, Arc::clone(&shared_ledger))),
        ) {
            error!(error = %e, "dashboard terminated with error");
            eprintln!("Dashboard error: {e}");
            std::process::exit(1);
        }
    } else {
        info!("starting TUI event loop");
        if let Err(e) = ui::run_with_feed(app, tail_feed(&cli.log_file, tail_offset)) {
            error!(error = %e, "dashboard terminated with error");
            eprintln!("Dashboard error: {e}");
            std::process::exit(1);
        }
    }

    info!("llm-dash exited cleanly");
}

/// Start following the log file (if any) from where the initial load stopped.
fn tail_feed(log_file: &Option<PathBuf>, offset: u64) -> Option<std::sync::mpsc::Receiver<String>> {
    log_file.as_ref().map(|path| {
        info!(path = %path.display(), offset, "tailing log file for new lines");
        llm_cost_dashboard::tail::follow(
            path.clone(),
            offset,
            std::time::Duration::from_millis(500),
        )
    })
}
