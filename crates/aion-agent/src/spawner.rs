use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;

use aion_config::config::Config;
use aion_providers::LlmProvider;
use aion_tools::edit::EditTool;
use aion_tools::exec_command::ExecCommandTool;
use aion_tools::glob::GlobTool;
use aion_tools::grep::GrepTool;
use aion_tools::read::ReadTool;
use aion_tools::registry::ToolRegistry;
use aion_tools::write::WriteTool;
use aion_types::message::TokenUsage;

use crate::engine::AgentEngine;
use crate::output::OutputSink;
use crate::output::null_sink::NullSink;
use crate::tool_policy::ToolPolicy;

// Re-export from aion-types — single source of truth
pub use aion_types::spawner::{ForkOverrides, Spawner, SubAgentConfig, SubAgentResult};

/// Longest a sub-agent may run. A sub-agent waiting on a stalled model stream
/// or a hung tool would otherwise keep its parent's turn open indefinitely.
pub const SUB_AGENT_TIME_LIMIT: Duration = Duration::from_secs(30 * 60);

/// Token usage of the sub-agents one parent has spawned.
///
/// Sub-agents add every model call as it finishes; the parent engine folds the
/// tally into its own totals. Usage therefore reaches the parent even when a
/// sub-agent is stopped or times out before returning a result.
#[derive(Clone, Default)]
pub struct SubAgentUsage(Arc<Mutex<TokenUsage>>);

impl SubAgentUsage {
    pub(crate) fn add(&self, usage: &TokenUsage) {
        let mut tally = self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        accumulate_usage(&mut tally, usage);
    }

    pub(crate) fn take(&self) -> TokenUsage {
        let mut tally = self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut *tally)
    }
}

/// Add `usage` to `total`, field by field.
pub(crate) fn accumulate_usage(total: &mut TokenUsage, usage: &TokenUsage) {
    total.input_tokens += usage.input_tokens;
    total.output_tokens += usage.output_tokens;
    total.cache_creation_tokens += usage.cache_creation_tokens;
    total.cache_read_tokens += usage.cache_read_tokens;
}

/// Spawns independent child agents that share the parent's LLM provider.
///
/// Sub-agents use a [`NullSink`] so their streaming output is silently
/// discarded.  Results are collected via `engine.run()` and returned to the
/// parent which emits them as a single `tool_result` event — matching the
/// Claude Code pattern where only the parent writes to stdout.
///
/// Children inherit the parent's runtime tool policy. Fork overrides can
/// further narrow that policy, but cannot restore tools denied to the parent.
pub struct AgentSpawner {
    provider: Arc<dyn LlmProvider>,
    base_config: Config,
    cwd: PathBuf,
    runtime_env: Vec<(String, String)>,
    tool_policy: ToolPolicy,
    usage: SubAgentUsage,
    time_limit: Duration,
}

impl AgentSpawner {
    pub fn new(provider: Arc<dyn LlmProvider>, config: Config, cwd: PathBuf, tool_policy: ToolPolicy) -> Self {
        Self::new_with_env(provider, config, cwd, Vec::new(), tool_policy)
    }

    pub fn new_with_env(
        provider: Arc<dyn LlmProvider>,
        config: Config,
        cwd: PathBuf,
        runtime_env: Vec<(String, String)>,
        tool_policy: ToolPolicy,
    ) -> Self {
        Self {
            provider,
            base_config: config,
            cwd,
            runtime_env,
            tool_policy,
            usage: SubAgentUsage::default(),
            time_limit: SUB_AGENT_TIME_LIMIT,
        }
    }

    /// Replace the default [`SUB_AGENT_TIME_LIMIT`].
    pub fn with_time_limit(mut self, time_limit: Duration) -> Self {
        self.time_limit = time_limit;
        self
    }

    /// Tally the parent engine folds into its totals; see [`SubAgentUsage`].
    pub fn usage(&self) -> SubAgentUsage {
        self.usage.clone()
    }

    /// Spawn a single sub-agent and wait for result.
    pub async fn spawn_one(&self, sub_config: SubAgentConfig) -> SubAgentResult {
        let mut config = self.base_config.clone();
        config.max_turns = Some(sub_config.max_turns);
        config.max_tokens = Some(sub_config.max_tokens);
        if let Some(sp) = sub_config.system_prompt.clone() {
            config.system_prompt = Some(sp);
        }
        config.session.enabled = false;
        config.tools.auto_approve = true;

        tracing::info!(target: "aion_agent", cwd = %self.cwd.display(), "sub-agent spawned with workspace cwd");

        let child_policy = effective_child_tool_policy(&self.tool_policy, &[]);
        let tools = build_tool_registry(&child_policy, &self.cwd, &self.runtime_env);
        let output: Arc<dyn OutputSink> = Arc::new(NullSink);
        let mut engine = AgentEngine::new_with_provider_and_env(
            self.provider.clone(),
            config,
            tools,
            output,
            self.cwd.clone(),
            self.runtime_env.clone(),
        );
        engine.set_tool_policy(child_policy);

        self.run_sub_agent(engine, sub_config).await
    }

    /// Spawn multiple sub-agents in parallel.
    ///
    /// The sub-agents live only as long as this future: when the parent's turn
    /// is stopped and the future is dropped, every sub-agent still running is
    /// aborted instead of carrying on with model calls and auto-approved tools.
    pub async fn spawn_parallel(&self, sub_configs: Vec<SubAgentConfig>) -> Vec<SubAgentResult> {
        let mut tasks = AbortOnDrop(
            sub_configs
                .into_iter()
                .map(|config| {
                    let spawner = self.clone_for_spawn();
                    tokio::spawn(async move { spawner.spawn_one(config).await })
                })
                .collect(),
        );

        let mut results = Vec::new();
        for task in tasks.0.iter_mut() {
            match task.await {
                Ok(result) => results.push(result),
                Err(e) => results.push(SubAgentResult {
                    name: "unknown".to_string(),
                    text: format!("Task join error: {}", e),
                    usage: TokenUsage::default(),
                    turns: 0,
                    is_error: true,
                }),
            }
        }
        results
    }

    fn clone_for_spawn(&self) -> Self {
        Self {
            provider: self.provider.clone(),
            base_config: self.base_config.clone(),
            cwd: self.cwd.clone(),
            runtime_env: self.runtime_env.clone(),
            tool_policy: self.tool_policy.clone(),
            usage: self.usage.clone(),
            time_limit: self.time_limit,
        }
    }

    /// Run a prepared sub-agent engine within the time limit, reporting its
    /// usage to the parent's tally as it goes.
    async fn run_sub_agent(&self, mut engine: AgentEngine, sub_config: SubAgentConfig) -> SubAgentResult {
        engine.set_usage_report(self.usage.clone());
        let outcome = tokio::time::timeout(self.time_limit, engine.run(&sub_config.prompt, "")).await;
        match outcome {
            Ok(Ok(result)) => SubAgentResult {
                name: sub_config.name,
                text: result.text,
                usage: result.usage,
                turns: result.turns,
                is_error: false,
            },
            Ok(Err(e)) => SubAgentResult {
                name: sub_config.name,
                text: format!("Sub-agent error: {}", e),
                usage: engine.total_usage(),
                turns: 0,
                is_error: true,
            },
            Err(_) => {
                tracing::warn!(
                    target: "aion_agent",
                    name = %sub_config.name,
                    limit_secs = self.time_limit.as_secs(),
                    "sub-agent stopped at its time limit"
                );
                SubAgentResult {
                    text: format!(
                        "Sub-agent '{}' was stopped after {} without finishing; its partial work is lost. \
                         Continue the task yourself or hand out smaller pieces.",
                        sub_config.name,
                        describe_duration(self.time_limit)
                    ),
                    name: sub_config.name,
                    usage: engine.total_usage(),
                    turns: 0,
                    is_error: true,
                }
            }
        }
    }
}

fn describe_duration(duration: Duration) -> String {
    let secs = duration.as_secs();
    if secs >= 60 && secs.is_multiple_of(60) {
        format!("{} minutes", secs / 60)
    } else {
        format!("{secs} seconds")
    }
}

#[async_trait]
impl Spawner for AgentSpawner {
    async fn spawn_fork(&self, sub_config: SubAgentConfig, overrides: ForkOverrides) -> SubAgentResult {
        let mut config = self.base_config.clone();
        config.max_turns = Some(sub_config.max_turns);
        config.max_tokens = Some(sub_config.max_tokens);
        if let Some(sp) = sub_config.system_prompt.clone() {
            config.system_prompt = Some(sp);
        }
        config.session.enabled = false;
        config.tools.auto_approve = true;
        if let Some(model) = overrides.model.clone() {
            config.model = model;
        }

        let child_policy = effective_child_tool_policy(&self.tool_policy, &overrides.allowed_tools);
        let tools = build_tool_registry(&child_policy, &self.cwd, &self.runtime_env);
        let output: Arc<dyn OutputSink> = Arc::new(NullSink);
        let mut engine = AgentEngine::new_with_provider_and_env(
            self.provider.clone(),
            config,
            tools,
            output,
            self.cwd.clone(),
            self.runtime_env.clone(),
        );
        engine.set_initial_reasoning_effort(overrides.effort.clone());
        engine.set_tool_policy(child_policy);

        self.run_sub_agent(engine, sub_config).await
    }
}

/// Sub-agent tasks that are aborted when their parent stops waiting for them.
/// A finished task ignores the abort.
pub(crate) struct AbortOnDrop(Vec<tokio::task::JoinHandle<SubAgentResult>>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        for task in &self.0 {
            task.abort();
        }
    }
}

fn effective_child_tool_policy(parent: &ToolPolicy, allowed_tools: &[String]) -> ToolPolicy {
    if allowed_tools.is_empty() {
        return parent.clone();
    }

    ToolPolicy::allow_only(
        allowed_tools
            .iter()
            .filter(|tool_name| parent.allows(tool_name))
            .cloned(),
    )
}

fn build_tool_registry(policy: &ToolPolicy, cwd: &Path, runtime_env: &[(String, String)]) -> ToolRegistry {
    let all_tools: Vec<(&str, Box<dyn aion_tools::Tool>)> = vec![
        ("Read", Box::new(ReadTool::new(None))),
        ("Write", Box::new(WriteTool::new(None))),
        ("Edit", Box::new(EditTool::new(None))),
        (
            "ExecCommand",
            Box::new(ExecCommandTool::new_with_env(cwd.to_path_buf(), runtime_env.to_vec())),
        ),
        ("Grep", Box::new(GrepTool::new(cwd.to_path_buf()))),
        ("Glob", Box::new(GlobTool::new(cwd.to_path_buf()))),
    ];

    let mut registry = ToolRegistry::new();
    for (name, tool) in all_tools {
        if policy.allows(name) {
            registry.register(tool);
        }
    }
    registry
}

#[cfg(test)]
#[path = "spawner_test.rs"]
mod spawner_test;
