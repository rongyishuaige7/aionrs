mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aion_agent::engine::AgentEngine;
use aion_agent::output::terminal::TerminalSink;
use aion_agent::spawner::{AgentSpawner, SubAgentConfig};
use aion_agent::tool_policy::ToolPolicy;
use aion_providers::{LlmProvider, ProviderError};
use aion_tools::registry::ToolRegistry;
use aion_types::llm::{LlmEvent, LlmRequest};
use aion_types::message::{StopReason, TokenUsage};
use async_trait::async_trait;
use common::{MockLlmProvider, test_config};
use tokio::sync::mpsc;

struct ToolRecordingProvider {
    tool_names: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl LlmProvider for ToolRecordingProvider {
    async fn stream(&self, request: &LlmRequest) -> Result<mpsc::Receiver<LlmEvent>, ProviderError> {
        let mut tool_names: Vec<_> = request.tools.iter().map(|tool| tool.name.clone()).collect();
        tool_names.sort();
        *self.tool_names.lock().unwrap() = tool_names;

        let (tx, rx) = mpsc::channel(2);
        tx.try_send(LlmEvent::TextDelta("done".to_string())).unwrap();
        tx.try_send(LlmEvent::Done {
            stop_reason: StopReason::EndTurn,
            usage: TokenUsage::default(),
        })
        .unwrap();
        Ok(rx)
    }
}

/// Never answers; counts the requests it got and the ones abandoned.
struct HangingProvider {
    started: Arc<AtomicUsize>,
    abandoned: Arc<AtomicUsize>,
}

struct CountOnDrop(Arc<AtomicUsize>);

impl Drop for CountOnDrop {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl LlmProvider for HangingProvider {
    async fn stream(&self, _request: &LlmRequest) -> Result<mpsc::Receiver<LlmEvent>, ProviderError> {
        let _abandoned = CountOnDrop(Arc::clone(&self.abandoned));
        self.started.fetch_add(1, Ordering::SeqCst);
        std::future::pending().await
    }
}

/// Answers the first request with a tool call, then never answers again.
struct ToolThenHangProvider {
    calls: AtomicUsize,
}

#[async_trait]
impl LlmProvider for ToolThenHangProvider {
    async fn stream(&self, _request: &LlmRequest) -> Result<mpsc::Receiver<LlmEvent>, ProviderError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) > 0 {
            std::future::pending::<()>().await;
        }
        let (tx, rx) = mpsc::channel(4);
        tx.try_send(LlmEvent::ToolUse {
            id: "t1".to_string(),
            name: "Read".to_string(),
            input: serde_json::json!({ "file_path": "/nonexistent/aionrs-spawn-test" }),
            extra: None,
        })
        .unwrap();
        tx.try_send(LlmEvent::Done {
            stop_reason: StopReason::ToolUse,
            usage: TokenUsage {
                input_tokens: 80,
                output_tokens: 30,
                ..Default::default()
            },
        })
        .unwrap();
        Ok(rx)
    }
}

/// A parent engine whose own model is never called in these tests.
fn parent_engine() -> AgentEngine {
    AgentEngine::new_with_provider(
        Arc::new(MockLlmProvider::with_text_response("unused")),
        test_config(),
        ToolRegistry::new(),
        Arc::new(TerminalSink::new(true)),
        std::env::temp_dir(),
    )
}

// ---------------------------------------------------------------------------
// Helper: build a minimal SubAgentConfig for testing
// ---------------------------------------------------------------------------

fn make_sub_config(name: &str) -> SubAgentConfig {
    SubAgentConfig {
        name: name.to_string(),
        prompt: format!("Task for {}", name),
        max_turns: 5,
        max_tokens: 1024,
        system_prompt: None,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Single sub-agent executes and returns the expected text result.
#[tokio::test]
async fn test_spawn_single_agent() {
    let provider = Arc::new(MockLlmProvider::with_text_response("Sub-agent done"));
    let spawner = AgentSpawner::new(provider, test_config(), std::env::temp_dir(), ToolPolicy::Unrestricted);

    let result = spawner.spawn_one(make_sub_config("agent-1")).await;

    assert_eq!(result.text, "Sub-agent done");
    assert!(!result.is_error, "expected no error, got: {}", result.text);
    assert_eq!(result.turns, 1);
    assert_eq!(result.name, "agent-1");
}

#[tokio::test]
async fn restricted_parent_policy_limits_spawned_agent_tools() {
    let tool_names = Arc::new(Mutex::new(Vec::new()));
    let provider = Arc::new(ToolRecordingProvider {
        tool_names: Arc::clone(&tool_names),
    });
    let spawner = AgentSpawner::new(
        provider,
        test_config(),
        std::env::temp_dir(),
        ToolPolicy::allow_only(["Spawn", "Read", "Grep"]),
    );

    let result = spawner.spawn_one(make_sub_config("restricted-agent")).await;

    assert!(!result.is_error, "expected restricted sub-agent to complete");
    assert_eq!(*tool_names.lock().unwrap(), vec!["Grep", "Read"]);
}

/// Parallel sub-agents all complete successfully and return distinct results.
#[tokio::test]
async fn test_spawn_parallel_agents() {
    // Provide one turn sequence per sub-agent; each stream() call pops one entry.
    let make_turn = |text: &str| {
        vec![
            LlmEvent::TextDelta(text.to_string()),
            LlmEvent::Done {
                stop_reason: StopReason::EndTurn,
                usage: TokenUsage {
                    input_tokens: 10,
                    output_tokens: 5,
                    cache_creation_tokens: 0,
                    cache_read_tokens: 0,
                },
            },
        ]
    };

    let provider = Arc::new(MockLlmProvider::with_turns(vec![
        make_turn("result-A"),
        make_turn("result-B"),
        make_turn("result-C"),
    ]));

    let spawner = AgentSpawner::new(provider, test_config(), std::env::temp_dir(), ToolPolicy::Unrestricted);

    let sub_configs = vec![
        make_sub_config("agent-A"),
        make_sub_config("agent-B"),
        make_sub_config("agent-C"),
    ];

    let results = spawner.spawn_parallel(sub_configs).await;

    assert_eq!(results.len(), 3, "expected 3 results from 3 sub-agents");

    for result in &results {
        assert!(
            !result.is_error,
            "sub-agent '{}' returned an error: {}",
            result.name, result.text
        );
    }

    // Each result should contain one of the expected texts (order may vary due
    // to concurrent scheduling, so we just verify the full set is covered).
    let texts: std::collections::HashSet<&str> = results.iter().map(|r| r.text.as_str()).collect();
    assert!(texts.contains("result-A"), "missing result-A");
    assert!(texts.contains("result-B"), "missing result-B");
    assert!(texts.contains("result-C"), "missing result-C");
}

/// The same provider Arc is reused across sequentially spawned sub-agents.
#[tokio::test]
async fn test_spawn_shares_provider() {
    // Two turns: one for each sequential sub-agent call.
    let provider = Arc::new(MockLlmProvider::with_turns(vec![
        vec![
            LlmEvent::TextDelta("first".to_string()),
            LlmEvent::Done {
                stop_reason: StopReason::EndTurn,
                usage: TokenUsage {
                    input_tokens: 10,
                    output_tokens: 5,
                    cache_creation_tokens: 0,
                    cache_read_tokens: 0,
                },
            },
        ],
        vec![
            LlmEvent::TextDelta("second".to_string()),
            LlmEvent::Done {
                stop_reason: StopReason::EndTurn,
                usage: TokenUsage {
                    input_tokens: 10,
                    output_tokens: 5,
                    cache_creation_tokens: 0,
                    cache_read_tokens: 0,
                },
            },
        ],
    ]));

    // Both sub-agents share the same underlying provider via Arc.
    let provider_dyn: Arc<dyn aion_providers::LlmProvider> = provider;
    let spawner = AgentSpawner::new(
        Arc::clone(&provider_dyn),
        test_config(),
        std::env::temp_dir(),
        ToolPolicy::Unrestricted,
    );

    let result1 = spawner.spawn_one(make_sub_config("seq-1")).await;
    let result2 = spawner.spawn_one(make_sub_config("seq-2")).await;

    assert!(!result1.is_error, "seq-1 errored: {}", result1.text);
    assert!(!result2.is_error, "seq-2 errored: {}", result2.text);
    assert_eq!(result1.text, "first");
    assert_eq!(result2.text, "second");
}

/// An LLM error event causes the sub-agent result to be marked as an error.
#[tokio::test]
async fn test_spawn_agent_error_captured() {
    // Emit an Error event — the engine converts this to AgentError::ApiError,
    // which spawner catches and stores in SubAgentResult::is_error.
    let provider = Arc::new(MockLlmProvider::with_events(vec![LlmEvent::Error(
        "provider failed".to_string(),
    )]));

    let spawner = AgentSpawner::new(provider, test_config(), std::env::temp_dir(), ToolPolicy::Unrestricted);

    let result = spawner.spawn_one(make_sub_config("error-agent")).await;

    assert!(result.is_error, "expected is_error=true");
    assert!(
        result.text.to_lowercase().contains("error"),
        "expected error message to contain 'error', got: {}",
        result.text
    );
}

/// Stopping the parent's turn drops the Spawn future; the sub-agents it
/// started must stop with it rather than run on detached.
#[tokio::test]
async fn dropping_spawn_parallel_aborts_its_sub_agents() {
    let started = Arc::new(AtomicUsize::new(0));
    let abandoned = Arc::new(AtomicUsize::new(0));
    let provider = Arc::new(HangingProvider {
        started: Arc::clone(&started),
        abandoned: Arc::clone(&abandoned),
    });
    let spawner = AgentSpawner::new(provider, test_config(), std::env::temp_dir(), ToolPolicy::Unrestricted);

    let run = spawner.spawn_parallel(vec![make_sub_config("hang-a"), make_sub_config("hang-b")]);
    let waited = tokio::time::timeout(Duration::from_millis(300), run).await;
    assert!(waited.is_err(), "hanging sub-agents cannot finish");
    assert_eq!(
        started.load(Ordering::SeqCst),
        2,
        "both sub-agents should have reached the provider"
    );

    for _ in 0..100 {
        if abandoned.load(Ordering::SeqCst) == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(abandoned.load(Ordering::SeqCst), 2, "both sub-agents should be aborted");
}

/// Usage of a sub-agent that finishes is folded into its parent's totals once.
#[tokio::test]
async fn finished_sub_agent_usage_reaches_the_parent() {
    let provider = Arc::new(MockLlmProvider::with_text_response("done"));
    let spawner = AgentSpawner::new(provider, test_config(), std::env::temp_dir(), ToolPolicy::Unrestricted);
    let mut parent = parent_engine();
    parent.set_sub_agent_usage(spawner.usage());

    let result = spawner.spawn_one(make_sub_config("counted")).await;

    assert!(!result.is_error, "{}", result.text);
    assert_eq!(result.usage.input_tokens, 100);
    assert_eq!(parent.total_usage().input_tokens, 100);
    assert_eq!(parent.total_usage().output_tokens, 50, "folding must not count twice");
}

/// A sub-agent stuck on the model is stopped at its time limit, and the
/// tokens it had already spent still reach the parent.
#[tokio::test]
async fn stuck_sub_agent_stops_at_its_time_limit_and_keeps_its_usage() {
    let provider = Arc::new(ToolThenHangProvider {
        calls: AtomicUsize::new(0),
    });
    let spawner = AgentSpawner::new(provider, test_config(), std::env::temp_dir(), ToolPolicy::Unrestricted)
        .with_time_limit(Duration::from_millis(500));
    let mut parent = parent_engine();
    parent.set_sub_agent_usage(spawner.usage());

    let results = spawner.spawn_parallel(vec![make_sub_config("stuck")]).await;

    assert_eq!(results.len(), 1);
    assert!(results[0].is_error);
    assert!(results[0].text.contains("was stopped after"), "{}", results[0].text);
    assert_eq!(results[0].usage.input_tokens, 80);
    let total = parent.total_usage();
    assert_eq!(total.input_tokens, 80);
    assert_eq!(total.output_tokens, 30);
}
