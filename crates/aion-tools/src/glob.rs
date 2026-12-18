use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

use async_trait::async_trait;
use glob::{MatchOptions, Pattern};
use serde_json::{Value, json};

use aion_protocol::events::ToolCategory;
use aion_types::tool::{JsonSchema, ToolResult};

use crate::Tool;

const MAX_RESULTS: usize = 100;

/// Wall-clock time one search may take before it reports what it found.
const SEARCH_TIME_BUDGET: Duration = Duration::from_secs(20);

/// Directory entries one search may look at before it reports what it found.
const SEARCH_ENTRY_BUDGET: usize = 1_000_000;

/// Directories a recursive search does not enter unless the pattern names
/// them: they are large, rarely what the model is after, and a pattern that
/// matches nothing would otherwise walk all of them.
const SKIPPED_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    ".venv",
    "__pycache__",
    ".cache",
    ".Trash",
    "Library",
];

/// How often the walker reads the clock, in directory entries.
const DEADLINE_CHECK_INTERVAL: usize = 256;

pub struct GlobTool {
    cwd: PathBuf,
    time_budget: Duration,
    entry_budget: usize,
}

impl GlobTool {
    pub fn new(cwd: PathBuf) -> Self {
        Self {
            cwd,
            time_budget: SEARCH_TIME_BUDGET,
            entry_budget: SEARCH_ENTRY_BUDGET,
        }
    }

    #[cfg(test)]
    fn with_budgets(cwd: PathBuf, time_budget: Duration, entry_budget: usize) -> Self {
        Self {
            cwd,
            time_budget,
            entry_budget,
        }
    }
}

#[async_trait]
impl Tool for GlobTool {
    fn name(&self) -> &str {
        "Glob"
    }

    fn description(&self) -> &str {
        "Fast file pattern matching tool that works with any codebase size.\n\n\
         - Supports glob patterns like \"**/*.rs\" or \"src/**/*.ts\".\n\
         - Returns matching file paths sorted by modification time (newest first).\n\
         - Returns at most 100 results. Only returns files, not directories.\n\
         - The path parameter defaults to the current working directory.\n\
         - .git, node_modules, target, .venv, __pycache__, .cache, .Trash and Library \
         are skipped unless the pattern names them; symlinked directories are not entered.\n\
         - A search stops after 20 seconds and returns what it found; keep `path` as \
         narrow as you can instead of searching a whole home directory or disk.\n\
         - Use this tool when you need to find files by name or extension patterns."
    }

    fn input_schema(&self) -> JsonSchema {
        json!({
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern, e.g. \"**/*.rs\""
                },
                "path": {
                    "type": "string",
                    "description": "Root directory (default: cwd)"
                }
            },
            "required": ["pattern"]
        })
    }

    fn is_concurrency_safe(&self, _input: &Value) -> bool {
        true
    }

    async fn execute(&self, input: Value) -> ToolResult {
        let Some(pattern) = input["pattern"].as_str() else {
            return ToolResult {
                content: "Missing required parameter: pattern".to_string(),
                is_error: true,
            };
        };

        let root = input["path"].as_str().unwrap_or(".");
        let root_path = if Path::new(root).is_relative() {
            self.cwd.join(root)
        } else {
            PathBuf::from(root)
        };

        tracing::debug!(cwd = %self.cwd.display(), resolved_root = %root_path.display(), pattern = %pattern, "GlobTool scanning");

        let search = match Search::new(&root_path, pattern) {
            Ok(search) => search,
            Err(e) => {
                return ToolResult {
                    content: format!("Invalid glob pattern: {}", e),
                    is_error: true,
                };
            }
        };

        // The walk is blocking filesystem work, so it runs off the async
        // workers. Dropping this future (the turn was stopped) drops the guard,
        // which tells the walk to stop at its next entry.
        let guard = CancelOnDrop::default();
        let cancelled = guard.flag();
        let budget = Budget {
            deadline: Instant::now() + self.time_budget,
            entries: self.entry_budget,
        };
        let walk = tokio::task::spawn_blocking(move || search.run(&cancelled, budget));
        let outcome = match walk.await {
            Ok(outcome) => outcome,
            Err(e) => {
                return ToolResult {
                    content: format!("Glob search failed: {}", e),
                    is_error: true,
                };
            }
        };
        drop(guard);

        render(outcome, &root_path)
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Info
    }

    fn describe(&self, input: &Value) -> String {
        let pattern = input.get("pattern").and_then(|v| v.as_str()).unwrap_or("*");
        format!("Search for {}", pattern)
    }
}

/// Sets its flag when dropped, so a blocking walk learns that nobody waits
/// for it any more.
#[derive(Default)]
struct CancelOnDrop(Arc<AtomicBool>);

impl CancelOnDrop {
    fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.0)
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy)]
struct Budget {
    deadline: Instant,
    entries: usize,
}

/// Why a walk ended before it had looked everywhere it could match.
#[derive(Debug, PartialEq, Eq)]
enum Cutoff {
    Time,
    Entries,
    Cancelled,
}

struct Outcome {
    files: Vec<(SystemTime, PathBuf)>,
    entries_seen: usize,
    elapsed: Duration,
    cutoff: Option<Cutoff>,
    skipped_dirs: bool,
}

/// One search: the directory the walk starts from, the part of the pattern
/// still to match below it, and how deep a match can lie.
struct Search {
    walk_root: PathBuf,
    matcher: Option<Pattern>,
    max_depth: Option<usize>,
    pattern: String,
}

const MATCH_OPTIONS: MatchOptions = MatchOptions {
    case_sensitive: true,
    // `*` stays inside one path component, as it does for `glob::glob`.
    require_literal_separator: true,
    require_literal_leading_dot: false,
};

fn has_glob_metachars(component: &str) -> bool {
    component.contains(['*', '?', '['])
}

impl Search {
    fn new(root_path: &Path, pattern: &str) -> Result<Self, glob::PatternError> {
        let absolute = Path::new(pattern).is_absolute() || pattern.starts_with('/');
        let mut walk_root = if absolute {
            Path::new(pattern)
                .ancestors()
                .last()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("/"))
        } else {
            root_path.to_path_buf()
        };

        let components: Vec<&str> = pattern
            .split(['/', '\\'])
            .filter(|c| !c.is_empty() && *c != ".")
            .skip_while(|c| absolute && c.ends_with(':'))
            .collect();

        // Leading literal components only name where to start.
        let literal = components.iter().take_while(|c| !has_glob_metachars(c)).count();
        for component in &components[..literal] {
            walk_root.push(component);
        }
        let rest = &components[literal..];

        let matcher = if rest.is_empty() {
            None
        } else {
            Some(Pattern::new(&rest.join("/"))?)
        };
        let max_depth = (!rest.contains(&"**")).then_some(rest.len());

        Ok(Self {
            walk_root,
            matcher,
            max_depth,
            pattern: pattern.to_string(),
        })
    }

    fn skips(&self, dir_name: &str) -> bool {
        SKIPPED_DIRS.contains(&dir_name) && !self.pattern.contains(dir_name)
    }

    fn run(self, cancelled: &AtomicBool, budget: Budget) -> Outcome {
        let started = Instant::now();
        let mut outcome = Outcome {
            files: Vec::new(),
            entries_seen: 0,
            elapsed: Duration::ZERO,
            cutoff: None,
            skipped_dirs: false,
        };

        let Some(matcher) = &self.matcher else {
            // A pattern without wildcards names one file.
            if self.walk_root.is_file() {
                outcome.files.push((modified(&self.walk_root), self.walk_root.clone()));
            }
            outcome.elapsed = started.elapsed();
            return outcome;
        };

        let mut stack = vec![(self.walk_root.clone(), 0usize)];
        'walk: while let Some((dir, depth)) = stack.pop() {
            let Ok(read) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut entries: Vec<std::fs::DirEntry> = read.filter_map(Result::ok).collect();
            entries.sort_by_cached_key(|e| e.file_name());

            let mut subdirs = Vec::new();
            for entry in entries {
                if cancelled.load(Ordering::Relaxed) {
                    outcome.cutoff = Some(Cutoff::Cancelled);
                    break 'walk;
                }
                outcome.entries_seen += 1;
                if outcome.entries_seen > budget.entries {
                    outcome.cutoff = Some(Cutoff::Entries);
                    break 'walk;
                }
                if outcome.entries_seen.is_multiple_of(DEADLINE_CHECK_INTERVAL) && Instant::now() >= budget.deadline {
                    outcome.cutoff = Some(Cutoff::Time);
                    break 'walk;
                }

                let Ok(file_type) = entry.file_type() else {
                    continue;
                };
                let path = entry.path();
                let child_depth = depth + 1;

                if file_type.is_dir() {
                    if self.max_depth.is_some_and(|max| child_depth >= max) {
                        continue;
                    }
                    if self.skips(&entry.file_name().to_string_lossy()) {
                        outcome.skipped_dirs = true;
                        continue;
                    }
                    subdirs.push((path, child_depth));
                    continue;
                }

                // A symlink counts when it points at a file; symlinked
                // directories are never entered, so a link cycle cannot loop.
                let is_file = file_type.is_file() || (file_type.is_symlink() && path.is_file());
                if !is_file {
                    continue;
                }
                let Ok(relative) = path.strip_prefix(&self.walk_root) else {
                    continue;
                };
                if matcher.matches_path_with(relative, MATCH_OPTIONS) {
                    outcome.files.push((modified(&path), path));
                    if outcome.files.len() >= MAX_RESULTS {
                        break 'walk;
                    }
                }
            }
            // Depth-first in name order.
            stack.extend(subdirs.into_iter().rev());
        }

        outcome.elapsed = started.elapsed();
        outcome
    }
}

fn modified(path: &Path) -> SystemTime {
    path.metadata()
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn render(outcome: Outcome, root_path: &Path) -> ToolResult {
    let Outcome {
        mut files,
        entries_seen,
        elapsed,
        cutoff,
        skipped_dirs,
    } = outcome;

    // Sort by modification time, newest first
    files.sort_by_key(|f| std::cmp::Reverse(f.0));
    let mut lines: Vec<String> = files
        .into_iter()
        .map(|(_, path)| path.strip_prefix(root_path).unwrap_or(&path).display().to_string())
        .collect();

    let stopped = match cutoff {
        Some(Cutoff::Time) | Some(Cutoff::Entries) => Some(format!(
            "The search stopped after {:.0}s and {} directory entries before it had looked everywhere, \
             so results may be incomplete. Narrow `path` or make the pattern more specific.",
            elapsed.as_secs_f64(),
            entries_seen
        )),
        Some(Cutoff::Cancelled) | None => None,
    };

    if lines.is_empty() {
        let mut content = "No files matched the pattern".to_string();
        if let Some(stopped) = stopped {
            content.push_str(". ");
            content.push_str(&stopped);
        } else if skipped_dirs {
            content.push_str(" (.git, node_modules, target and similar directories were skipped; name one in the pattern to search inside it)");
        }
        return ToolResult {
            content,
            is_error: false,
        };
    }

    if let Some(stopped) = stopped {
        lines.push(String::new());
        lines.push(stopped);
    }
    ToolResult {
        content: lines.join("\n"),
        is_error: false,
    }
}

#[cfg(test)]
#[path = "glob_test.rs"]
mod glob_test;
