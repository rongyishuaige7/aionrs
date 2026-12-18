//! Microcompact: clear old tool result content without any LLM call.
//!
//! This is the lightest compaction level.  It walks the conversation,
//! identifies tool results from compactable tools, and replaces the
//! content of all but the N most recent with a short placeholder.

use std::collections::{HashMap, HashSet};

use aion_config::compact::CompactConfig;
use aion_types::message::{ContentBlock, Message, Role};
use chrono::Utc;

/// Placeholder that replaces cleared tool result content. Only results the
/// model has already answered to are cleared, so the placeholder can say so.
pub const CLEARED_TOOL_RESULT: &str = "[Old tool result cleared to save context. You have already seen it; \
                                       run the tool again only if you need the exact output.]";

/// Placeholder written by earlier versions; histories may still hold it.
const LEGACY_CLEARED_TOOL_RESULT: &str = "[Tool result cleared]";

fn is_cleared(content: &str) -> bool {
    content == CLEARED_TOOL_RESULT || content == LEGACY_CLEARED_TOOL_RESULT
}

/// Statistics returned after a microcompact pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicrocompactResult {
    /// Number of tool results whose content was cleared.
    pub cleared_count: usize,
    /// Rough estimate of tokens freed (content bytes / 4).
    pub estimated_tokens_freed: usize,
}

// ── Trigger checks ──────────────────────────────────────────────────────────

/// Decide whether microcompact should run.
///
/// Returns `true` if **either** trigger fires:
/// - **Time**: the most recent assistant message is older than
///   `config.micro_gap_seconds`.
/// - **Count**: total compactable (non-cleared) tool results exceed
///   `config.micro_keep_recent * 2`, and `context_tokens` has reached
///   `config.micro_count_min_context_pct` of the effective window. A model
///   that issues many tool calls per round would otherwise lose results
///   round after round while the context is nowhere near full.
pub fn should_microcompact(messages: &[Message], config: &CompactConfig, context_tokens: u64) -> bool {
    if !config.enabled {
        return false;
    }
    time_trigger(messages, config) || (context_is_filling(config, context_tokens) && count_trigger(messages, config))
}

fn context_is_filling(config: &CompactConfig, context_tokens: u64) -> bool {
    let effective_window = config.context_window.saturating_sub(config.output_reserve) as u64;
    context_tokens >= effective_window * u64::from(config.micro_count_min_context_pct) / 100
}

/// Time-based trigger: last assistant timestamp older than gap threshold.
fn time_trigger(messages: &[Message], config: &CompactConfig) -> bool {
    let last_assistant_ts = messages
        .iter()
        .rev()
        .filter(|m| m.role == Role::Assistant)
        .find_map(|m| m.timestamp);

    let Some(ts) = last_assistant_ts else {
        return false;
    };

    let gap = Utc::now().signed_duration_since(ts);
    gap.num_seconds() >= config.micro_gap_seconds as i64
}

/// Count-based trigger: compactable tool results > keep_recent * 2.
fn count_trigger(messages: &[Message], config: &CompactConfig) -> bool {
    let tool_names = build_tool_name_map(messages);
    let compactable_set: HashSet<&str> = config.compactable_tools.iter().map(String::as_str).collect();

    let count = count_compactable_results(messages, &tool_names, &compactable_set);
    count > config.micro_keep_recent * 2
}

// ── Core compaction ─────────────────────────────────────────────────────────

/// Clear old tool result content in-place.
///
/// Only results the model has already seen (those before the latest
/// assistant message) can be cleared: results it has not answered to yet
/// would come back as placeholders and send it straight back to the same
/// tools. Of the seen ones, keeps the `config.micro_keep_recent` most recent
/// compactable results (minimum 1) and replaces older ones with
/// [`CLEARED_TOOL_RESULT`]. Already-cleared results are left untouched and
/// do not count toward the keep budget.
pub fn microcompact(messages: &mut [Message], config: &CompactConfig) -> MicrocompactResult {
    let tool_names = build_tool_name_map(messages);
    let compactable_set: HashSet<&str> = config.compactable_tools.iter().map(String::as_str).collect();

    // Collect (message_index, block_index) of all compactable, non-cleared
    // tool results the model has seen, in conversation order.
    let seen_before = messages.iter().rposition(|m| m.role == Role::Assistant).unwrap_or(0);
    let targets: Vec<(usize, usize)> = collect_compactable_locations(messages, &tool_names, &compactable_set)
        .into_iter()
        .filter(|&(mi, _)| mi < seen_before)
        .collect();

    let keep = config.micro_keep_recent.max(1);
    if targets.len() <= keep {
        return MicrocompactResult {
            cleared_count: 0,
            estimated_tokens_freed: 0,
        };
    }

    let to_clear = &targets[..targets.len() - keep];

    let mut cleared_count = 0usize;
    let mut tokens_freed = 0usize;

    for &(mi, bi) in to_clear {
        if let ContentBlock::ToolResult { content, .. } = &mut messages[mi].content[bi] {
            // Rough token estimate: ~4 chars per token.
            tokens_freed += content.len() / 4;
            *content = CLEARED_TOOL_RESULT.to_string();
            cleared_count += 1;
        }
    }

    MicrocompactResult {
        cleared_count,
        estimated_tokens_freed: tokens_freed,
    }
}

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Build a map from tool_use_id → tool name by scanning ToolUse blocks
/// across all messages.
fn build_tool_name_map(messages: &[Message]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for msg in messages {
        for block in &msg.content {
            if let ContentBlock::ToolUse { id, name, .. } = block {
                map.insert(id.clone(), name.clone());
            }
        }
    }
    map
}

/// Count compactable, non-cleared tool results.
fn count_compactable_results(
    messages: &[Message],
    tool_names: &HashMap<String, String>,
    compactable_set: &HashSet<&str>,
) -> usize {
    messages
        .iter()
        .flat_map(|m| &m.content)
        .filter(|b| is_compactable_and_live(b, tool_names, compactable_set))
        .count()
}

/// Collect `(message_index, block_index)` of every compactable, non-cleared
/// tool result in conversation order.
fn collect_compactable_locations(
    messages: &[Message],
    tool_names: &HashMap<String, String>,
    compactable_set: &HashSet<&str>,
) -> Vec<(usize, usize)> {
    let mut locations = Vec::new();
    for (mi, msg) in messages.iter().enumerate() {
        for (bi, block) in msg.content.iter().enumerate() {
            if is_compactable_and_live(block, tool_names, compactable_set) {
                locations.push((mi, bi));
            }
        }
    }
    locations
}

/// A tool result is "compactable and live" when:
/// 1. It is a `ToolResult` variant.
/// 2. Its corresponding tool name is in the compactable set.
/// 3. Its content has not already been cleared.
fn is_compactable_and_live(
    block: &ContentBlock,
    tool_names: &HashMap<String, String>,
    compactable_set: &HashSet<&str>,
) -> bool {
    if let ContentBlock::ToolResult {
        tool_use_id, content, ..
    } = block
    {
        if is_cleared(content) {
            return false;
        }
        if let Some(name) = tool_names.get(tool_use_id) {
            return compactable_set.contains(name.as_str());
        }
    }
    false
}

#[cfg(test)]
#[path = "micro_test.rs"]
mod micro_test;
