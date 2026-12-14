//! One-shot spend reports: cost per day, per month, per session or per model.
//!
//! This is what `llm-dash --report daily` prints. It groups the records of a
//! [`CostLedger`](crate::CostLedger) (from a log file, Claude Code transcripts or an
//! OpenAI usage export) into rows with request, token and cache counts and the
//! dollar cost, plus a total row, as a terminal table or as JSON.
//!
//! Days and months are UTC calendar days and months of each record's timestamp.
//!
//! A model report shows where the money goes. To act on it per prompt, the
//! [Tensorust spend router](https://router.tensorust.com) picks the cheapest model
//! expected to keep answer quality for each request (also available as the
//! `tensorust/auto` model in `tokio-prompt-orchestrator`).
//! Router keys are self-serve: [subscribe](https://router.tensorust.com/api/checkout?plan=pro&channel=llm-cost-dashboard)
//! and the key is shown as soon as checkout completes.
//!
//! ```
//! use llm_cost_dashboard::report::{build_report, render_table, ReportPeriod};
//! use llm_cost_dashboard::CostRecord;
//!
//! let records = vec![
//!     CostRecord::new("gpt-4o-mini", "openai", 1_000, 500, 120),
//!     CostRecord::new("gpt-4o-mini", "openai", 2_000, 100, 90),
//! ];
//! let report = build_report(&records, ReportPeriod::Model, None, None);
//! assert_eq!(report.rows.len(), 1);
//! assert_eq!(report.total.requests, 2);
//! assert!(render_table(&report).contains("gpt-4o-mini"));
//! ```

use std::collections::{BTreeMap, BTreeSet};

use chrono::NaiveDate;
use serde::Serialize;

use crate::CostRecord;

/// How [`build_report`] groups records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReportPeriod {
    /// One row per UTC calendar day (`YYYY-MM-DD`), oldest first.
    Daily,
    /// One row per UTC calendar month (`YYYY-MM`), oldest first.
    Monthly,
    /// One row per session id (Claude Code session, or `--session` name),
    /// most expensive first. Records without a session id are grouped as `(none)`.
    Session,
    /// One row per model, most expensive first.
    Model,
}

impl std::str::FromStr for ReportPeriod {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "daily" | "day" => Ok(Self::Daily),
            "monthly" | "month" => Ok(Self::Monthly),
            "session" | "sessions" => Ok(Self::Session),
            "model" | "models" => Ok(Self::Model),
            other => Err(format!(
                "unknown report '{other}': expected daily, monthly, session or model"
            )),
        }
    }
}

impl ReportPeriod {
    fn label(self) -> &'static str {
        match self {
            Self::Daily => "Date",
            Self::Monthly => "Month",
            Self::Session => "Session",
            Self::Model => "Model",
        }
    }
}

/// One row of a [`Report`]: the totals for one day, month, session or model.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ReportRow {
    /// The day, month, session id or model this row covers.
    pub key: String,
    /// Number of requests.
    pub requests: u64,
    /// Uncached input tokens.
    pub input_tokens: u64,
    /// Output tokens.
    pub output_tokens: u64,
    /// Input tokens read from the prompt cache.
    pub cache_read_tokens: u64,
    /// Input tokens written to the prompt cache.
    pub cache_write_tokens: u64,
    /// Total cost in USD, cache reads and writes included.
    pub cost_usd: f64,
    /// Models seen in this row, sorted (for a model report, the model itself).
    pub models: Vec<String>,
}

impl ReportRow {
    fn add(&mut self, r: &CostRecord) {
        self.requests += 1;
        self.input_tokens += r.input_tokens;
        self.output_tokens += r.output_tokens;
        self.cache_read_tokens += r.cache.cache_read_tokens;
        self.cache_write_tokens += r.cache.cache_write_tokens;
        self.cost_usd += r.total_cost_usd;
    }
}

/// The result of [`build_report`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    /// How the rows are grouped.
    pub period: ReportPeriod,
    /// One row per group.
    pub rows: Vec<ReportRow>,
    /// The sum of every row (`key` is `"Total"`).
    pub total: ReportRow,
}

/// Group `records` into a [`Report`].
///
/// `since` and `until` keep only records whose UTC date falls in that inclusive
/// range; `None` leaves that side open.
pub fn build_report(
    records: &[CostRecord],
    period: ReportPeriod,
    since: Option<NaiveDate>,
    until: Option<NaiveDate>,
) -> Report {
    let mut groups: BTreeMap<String, (ReportRow, BTreeSet<String>)> = BTreeMap::new();
    let mut total = ReportRow { key: "Total".to_string(), ..ReportRow::default() };
    let mut total_models = BTreeSet::new();

    for r in records {
        let day = r.timestamp.date_naive();
        if since.is_some_and(|s| day < s) || until.is_some_and(|u| day > u) {
            continue;
        }
        let key = match period {
            ReportPeriod::Daily => day.format("%Y-%m-%d").to_string(),
            ReportPeriod::Monthly => day.format("%Y-%m").to_string(),
            ReportPeriod::Session => r.session_id.clone().unwrap_or_else(|| "(none)".to_string()),
            ReportPeriod::Model => r.model.clone(),
        };
        let entry = groups
            .entry(key.clone())
            .or_insert_with(|| (ReportRow { key, ..ReportRow::default() }, BTreeSet::new()));
        entry.0.add(r);
        entry.1.insert(r.model.clone());
        total.add(r);
        total_models.insert(r.model.clone());
    }

    let mut rows: Vec<ReportRow> = groups
        .into_values()
        .map(|(mut row, models)| {
            row.models = models.into_iter().collect();
            row
        })
        .collect();
    if matches!(period, ReportPeriod::Session | ReportPeriod::Model) {
        rows.sort_by(|a, b| b.cost_usd.total_cmp(&a.cost_usd).then_with(|| a.key.cmp(&b.key)));
    }
    total.models = total_models.into_iter().collect();
    Report { period, rows, total }
}

fn tokens(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn shorten(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let head: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

/// Render a [`Report`] as a plain-text table with a total row.
pub fn render_table(report: &Report) -> String {
    let key_w = report
        .rows
        .iter()
        .map(|r| r.key.chars().count().min(40))
        .chain([report.period.label().len(), 5])
        .max()
        .unwrap_or(5);
    let header = format!(
        "{:<key_w$}  {:>9}  {:>13}  {:>13}  {:>14}  {:>14}  {:>12}",
        report.period.label(),
        "Requests",
        "Input",
        "Output",
        "Cache read",
        "Cache write",
        "Cost (USD)",
    );
    let rule = "-".repeat(header.chars().count());
    let line = |r: &ReportRow| {
        format!(
            "{:<key_w$}  {:>9}  {:>13}  {:>13}  {:>14}  {:>14}  {:>12.2}",
            shorten(&r.key, 40),
            tokens(r.requests),
            tokens(r.input_tokens),
            tokens(r.output_tokens),
            tokens(r.cache_read_tokens),
            tokens(r.cache_write_tokens),
            r.cost_usd,
        )
    };
    let mut out = String::new();
    out.push_str(&header);
    out.push('\n');
    out.push_str(&rule);
    out.push('\n');
    for r in &report.rows {
        out.push_str(&line(r));
        out.push('\n');
    }
    out.push_str(&rule);
    out.push('\n');
    out.push_str(&line(&report.total));
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{TimeZone, Utc};

    fn rec(model: &str, day: u32, session: Option<&str>, input: u64) -> CostRecord {
        let mut r = CostRecord::new(model, "test", input, 100, 10);
        r.timestamp = Utc.with_ymd_and_hms(2026, 11, day, 12, 0, 0).unwrap();
        r.session_id = session.map(str::to_string);
        r
    }

    #[test]
    fn daily_rows_are_dated_and_sum_to_total() {
        let records = vec![
            rec("gpt-4o-mini", 1, None, 1_000),
            rec("gpt-4o", 1, None, 2_000),
            rec("gpt-4o-mini", 3, None, 500),
        ];
        let rep = build_report(&records, ReportPeriod::Daily, None, None);
        let keys: Vec<_> = rep.rows.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(keys, ["2026-11-01", "2026-11-03"]);
        assert_eq!(rep.rows[0].requests, 2);
        assert_eq!(rep.rows[0].models, ["gpt-4o", "gpt-4o-mini"]);
        let sum: f64 = rep.rows.iter().map(|r| r.cost_usd).sum();
        assert!((sum - rep.total.cost_usd).abs() < 1e-12);
        assert_eq!(rep.total.input_tokens, 3_500);
    }

    #[test]
    fn since_and_until_are_inclusive() {
        let records = vec![rec("m", 1, None, 1), rec("m", 2, None, 1), rec("m", 3, None, 1)];
        let d = |n| NaiveDate::from_ymd_opt(2026, 11, n).unwrap();
        let rep = build_report(&records, ReportPeriod::Daily, Some(d(2)), Some(d(2)));
        assert_eq!(rep.rows.len(), 1);
        assert_eq!(rep.total.requests, 1);
    }

    #[test]
    fn session_and_model_rows_sort_by_cost() {
        let records = vec![
            rec("gpt-4o-mini", 1, Some("cheap"), 1_000),
            rec("gpt-4o", 1, Some("dear"), 100_000),
            rec("gpt-4o", 1, None, 10),
        ];
        let rep = build_report(&records, ReportPeriod::Session, None, None);
        assert_eq!(rep.rows[0].key, "dear");
        assert!(rep.rows.iter().any(|r| r.key == "(none)"));
        let rep = build_report(&records, ReportPeriod::Model, None, None);
        assert_eq!(rep.rows[0].key, "gpt-4o");
    }

    #[test]
    fn monthly_groups_by_month() {
        let records = vec![rec("m", 1, None, 1), rec("m", 30, None, 1)];
        let rep = build_report(&records, ReportPeriod::Monthly, None, None);
        assert_eq!(rep.rows.len(), 1);
        assert_eq!(rep.rows[0].key, "2026-11");
    }

    #[test]
    fn table_has_header_rows_and_total() {
        let rep = build_report(&[rec("m", 1, None, 1_234_567)], ReportPeriod::Daily, None, None);
        let t = render_table(&rep);
        assert!(t.starts_with("Date"));
        assert!(t.contains("1,234,567"));
        assert!(t.lines().last().is_some_and(|l| l.starts_with("Total")));
    }

    #[test]
    fn period_parses() {
        assert_eq!("daily".parse::<ReportPeriod>(), Ok(ReportPeriod::Daily));
        assert_eq!("Monthly".parse::<ReportPeriod>(), Ok(ReportPeriod::Monthly));
        assert!("weekly".parse::<ReportPeriod>().is_err());
    }

    #[test]
    fn json_shape() {
        let rep = build_report(&[rec("m", 1, None, 1)], ReportPeriod::Daily, None, None);
        let v = serde_json::to_value(&rep).unwrap();
        assert_eq!(v["period"], "daily");
        assert_eq!(v["rows"][0]["key"], "2026-11-01");
        assert_eq!(v["total"]["requests"], 1);
    }
}
