//! Markdown report and row formatting.

use super::spec::Row;

/// Field name of a `diff` message (`"money: live 5, sim 10"` -> `"money"`).
pub(crate) fn first_field(message: &str) -> &str {
    message.split(':').next().unwrap_or("unknown")
}

/// Join diff messages, keeping the report row readable when a rerolled shop
/// produces several distributional differences at once.
pub(crate) fn summarize_messages(messages: &[String]) -> String {
    const LIMIT: usize = 4;
    if messages.len() <= LIMIT {
        messages.join("; ")
    } else {
        format!(
            "{}; … {} more",
            messages[..LIMIT].join("; "),
            messages.len() - LIMIT
        )
    }
}

/// Compact score text that stays readable in endless mode.
pub(crate) fn score_text(score: f64) -> String {
    if score == 0.0 {
        "0".to_string()
    } else if score.abs() >= 1e15 {
        format!("{score:.3e}")
    } else if score.fract() == 0.0 {
        format!("{score:.0}")
    } else {
        format!("{score:.2}")
    }
}

pub(crate) fn format_score(row: &Row) -> String {
    match &row.prediction {
        Some((score, min, max, _, _)) if min == max => score_text(*score),
        Some((_, min, max, _, _)) => format!("{}..{}", score_text(*min), score_text(*max)),
        None => "-".to_string(),
    }
}

pub(crate) fn format_money(row: &Row) -> String {
    match &row.prediction {
        Some((_, _, _, money, _)) => format!("{money:+.2}"),
        None => "-".to_string(),
    }
}

fn format_triggers(row: &Row) -> String {
    match &row.prediction {
        Some((_, _, _, _, triggers)) => triggers.to_string(),
        None => "-".to_string(),
    }
}

pub(crate) fn format_report(rows: &[Row], skipped: &[String], base_hand: &str) -> String {
    let mut report = String::new();
    report.push_str("# Jimbo differential matrix\n\n");
    report.push_str(
        "Client: vanilla Balatro, Red deck / White stake, \
         ante-8 small blind base save so test hands cannot clear.\n\n",
    );
    report.push_str(&format!("Base hand: {base_hand}\n\n"));

    let count = |prefix: &str| {
        rows.iter()
            .filter(|row| row.status.starts_with(prefix))
            .count()
    };
    let ok = count("OK");
    let fails = count("FAIL");
    let mismatches = count("MISMATCH") + count("MONEY_DIFF");
    let errors = count("ERROR");
    let cleared = count("CLEARED");
    let skips = count("SKIP");

    report.push_str("## Summary\n\n");
    report.push_str(&format!(
        "- scenarios: {}\n- OK: {}\n- FAIL: {}\n- mismatches: {}\n- errors: {}\n- cleared: {}\n- skipped: {}\n",
        rows.len(),
        ok,
        fails,
        mismatches,
        errors,
        cleared,
        skips
    ));
    report.push_str(&format!(
        "- unimplemented jokers skipped: {}\n\n",
        skipped.len()
    ));

    let interesting: Vec<&Row> = rows
        .iter()
        .filter(|row| !row.status.starts_with("OK"))
        .collect();
    if !interesting.is_empty() {
        report.push_str("## Mismatches / errors / skips\n\n");
        report.push_str("| scenario | boss | target | status | predicted score | actual | predicted $ | actual $ | triggers | detail |\n");
        report.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
        for row in interesting {
            report.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {:+} | {} | {} |\n",
                row.name,
                row.boss.as_deref().unwrap_or("-"),
                row.target
                    .map(score_text)
                    .unwrap_or_else(|| "-".to_string()),
                row.status,
                format_score(row),
                score_text(row.actual_score),
                format_money(row),
                row.actual_money,
                format_triggers(row),
                if row.detail.is_empty() {
                    "-"
                } else {
                    &row.detail
                }
            ));
        }
        report.push('\n');
    }

    report.push_str("## All scenarios\n\n");
    report.push_str(
        "| scenario | boss | target | status | predicted score | actual | predicted $ | actual $ | triggers | detail |\n",
    );
    report.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for row in rows {
        report.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {:+} | {} | {} |\n",
            row.name,
            row.boss.as_deref().unwrap_or("-"),
            row.target
                .map(score_text)
                .unwrap_or_else(|| "-".to_string()),
            row.status,
            format_score(row),
            score_text(row.actual_score),
            format_money(row),
            row.actual_money,
            format_triggers(row),
            if row.detail.is_empty() {
                "-"
            } else {
                &row.detail
            }
        ));
    }

    if !skipped.is_empty() {
        report.push_str("\n## Unimplemented jokers (skipped)\n\n");
        report.push_str(&skipped.join(", "));
        report.push('\n');
    }

    report
}
