use super::*;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    use tempfile::tempdir;

    use aion_types::tool::ToolResult;

    async fn run_glob(pattern: &str, path: &str) -> ToolResult {
        let tool = GlobTool::new(PathBuf::from(path));
        let input = json!({ "pattern": pattern, "path": path });
        tool.execute(input).await
    }

    #[tokio::test]
    async fn test_glob_matches_pattern() {
        let dir = tempdir().unwrap();
        let base = dir.path();

        fs::write(base.join("main.rs"), "fn main() {}").unwrap();
        fs::write(base.join("lib.rs"), "pub mod lib;").unwrap();
        fs::write(base.join("notes.txt"), "some notes").unwrap();
        fs::write(base.join("readme.md"), "# Readme").unwrap();

        let result = run_glob("*.rs", base.to_str().unwrap()).await;

        assert!(!result.is_error, "glob should succeed");
        let lines: Vec<&str> = result.content.lines().collect();
        assert_eq!(lines.len(), 2, "should match exactly 2 .rs files");
        for line in &lines {
            assert!(line.ends_with(".rs"), "each match should be a .rs file, got: {}", line);
        }
        assert!(!result.content.contains("notes.txt"), "should not include .txt files");
        assert!(!result.content.contains("readme.md"), "should not include .md files");
    }

    #[tokio::test]
    async fn test_glob_no_matches() {
        let dir = tempdir().unwrap();
        let base = dir.path();

        fs::write(base.join("main.rs"), "fn main() {}").unwrap();
        fs::write(base.join("lib.rs"), "pub mod lib;").unwrap();

        let result = run_glob("*.xyz", base.to_str().unwrap()).await;

        assert!(!result.is_error, "no-match glob should not be an error");
        assert_eq!(result.content, "No files matched the pattern");
    }

    #[tokio::test]
    async fn test_glob_with_limit() {
        let dir = tempdir().unwrap();
        let base = dir.path();

        for i in 0..5 {
            fs::write(base.join(format!("file_{}.txt", i)), format!("content {}", i)).unwrap();
        }

        let result = run_glob("*.txt", base.to_str().unwrap()).await;

        assert!(!result.is_error, "glob should succeed");
        let lines: Vec<&str> = result.content.lines().collect();
        assert_eq!(lines.len(), 5, "all 5 files should be returned");
    }

    #[tokio::test]
    async fn test_glob_recursive() {
        let dir = tempdir().unwrap();
        let base = dir.path();

        // Create nested directory structure
        let sub_a = base.join("a");
        let sub_b = base.join("a").join("b");
        fs::create_dir_all(&sub_b).unwrap();

        fs::write(base.join("root.txt"), "root level").unwrap();
        fs::write(sub_a.join("mid.txt"), "middle level").unwrap();
        fs::write(sub_b.join("deep.txt"), "deep level").unwrap();
        // Non-matching file
        fs::write(sub_a.join("skip.rs"), "not a txt").unwrap();

        let result = run_glob("**/*.txt", base.to_str().unwrap()).await;

        assert!(!result.is_error, "recursive glob should succeed");
        let lines: Vec<&str> = result.content.lines().collect();
        assert_eq!(lines.len(), 3, "should find 3 .txt files across all levels");
        assert!(result.content.contains("root.txt"), "should include root-level file");
        assert!(result.content.contains("mid.txt"), "should include mid-level file");
        assert!(result.content.contains("deep.txt"), "should include deep-level file");
        assert!(!result.content.contains("skip.rs"), "should not include .rs files");
    }

    #[tokio::test]
    async fn execute_uses_cwd_for_relative_path() {
        let tmp = tempdir().unwrap();
        fs::write(tmp.path().join("marker.txt"), "hello").unwrap();

        let tool = GlobTool::new(tmp.path().to_path_buf());
        let input = json!({"pattern": "marker.txt"});
        let result = tool.execute(input).await;
        assert!(!result.is_error, "unexpected error: {}", result.content);
        assert!(
            result.content.contains("marker.txt"),
            "should find marker.txt, got: {}",
            result.content
        );
    }

    #[tokio::test]
    async fn skips_heavy_directories_unless_the_pattern_names_them() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        fs::create_dir_all(base.join("src")).unwrap();
        fs::create_dir_all(base.join("web/node_modules/pkg")).unwrap();
        fs::write(base.join("src/target.txt"), "kept").unwrap();
        fs::write(base.join("web/node_modules/pkg/target.txt"), "skipped").unwrap();

        let result = run_glob("**/target.txt", base.to_str().unwrap()).await;
        assert_eq!(result.content, "src/target.txt");

        let named = run_glob("**/node_modules/**/target.txt", base.to_str().unwrap()).await;
        assert_eq!(named.content, "web/node_modules/pkg/target.txt");
    }

    #[tokio::test]
    async fn an_empty_result_says_heavy_directories_were_skipped() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        fs::create_dir_all(base.join(".git/objects")).unwrap();
        fs::write(base.join(".git/objects/only.txt"), "x").unwrap();

        let result = run_glob("**/only.txt", base.to_str().unwrap()).await;
        assert!(!result.is_error);
        assert!(
            result.content.starts_with("No files matched the pattern"),
            "got: {}",
            result.content
        );
        assert!(result.content.contains("were skipped"), "got: {}", result.content);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_symlink_cycle_is_not_followed() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        fs::create_dir_all(base.join("a")).unwrap();
        fs::write(base.join("a/real.txt"), "x").unwrap();
        std::os::unix::fs::symlink(base, base.join("a/loop")).unwrap();
        std::os::unix::fs::symlink(base.join("a/real.txt"), base.join("a/link.txt")).unwrap();

        let result = run_glob("**/*.txt", base.to_str().unwrap()).await;
        let mut lines: Vec<&str> = result.content.lines().collect();
        lines.sort_unstable();
        assert_eq!(lines, vec!["a/link.txt", "a/real.txt"]);
    }

    #[tokio::test]
    async fn a_search_over_its_entry_budget_reports_that_it_stopped() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        for i in 0..20 {
            let sub = base.join(format!("d{i:02}"));
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join("file.txt"), "x").unwrap();
        }

        let tool = GlobTool::with_budgets(base.to_path_buf(), Duration::from_secs(20), 25);
        let result = tool.execute(json!({ "pattern": "**/missing.md" })).await;
        assert!(!result.is_error);
        assert!(
            result.content.starts_with("No files matched the pattern."),
            "got: {}",
            result.content
        );
        assert!(
            result.content.contains("results may be incomplete"),
            "got: {}",
            result.content
        );

        let partial = tool.execute(json!({ "pattern": "**/file.txt" })).await;
        let found: Vec<&str> = partial.content.lines().filter(|l| l.ends_with("file.txt")).collect();
        assert!(!found.is_empty() && found.len() < 20, "got: {}", partial.content);
        assert!(
            partial.content.contains("results may be incomplete"),
            "got: {}",
            partial.content
        );
    }

    #[test]
    fn a_cancelled_walk_stops_before_reading_entries() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("a.txt"), "x").unwrap();

        let search = Search::new(dir.path(), "**/*.txt").unwrap();
        let cancelled = AtomicBool::new(true);
        let budget = Budget {
            deadline: Instant::now() + Duration::from_secs(20),
            entries: 100,
        };
        let outcome = search.run(&cancelled, budget);
        assert_eq!(outcome.cutoff, Some(Cutoff::Cancelled));
        assert!(outcome.files.is_empty());
        assert_eq!(outcome.entries_seen, 0);
    }

    #[test]
    fn dropping_the_guard_cancels_the_walk() {
        let guard = CancelOnDrop::default();
        let flag = guard.flag();
        assert!(!flag.load(Ordering::Relaxed));
        drop(guard);
        assert!(flag.load(Ordering::Relaxed));
    }

    #[tokio::test]
    async fn a_star_stays_inside_one_directory() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        fs::create_dir_all(base.join("src/deep")).unwrap();
        fs::write(base.join("src/a.rs"), "").unwrap();
        fs::write(base.join("src/deep/b.rs"), "").unwrap();
        fs::write(base.join("top.rs"), "").unwrap();

        assert_eq!(run_glob("src/*.rs", base.to_str().unwrap()).await.content, "src/a.rs");
        assert_eq!(run_glob("*.rs", base.to_str().unwrap()).await.content, "top.rs");
    }

    #[tokio::test]
    async fn an_absolute_pattern_searches_where_it_points() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        fs::create_dir_all(base.join("x/y")).unwrap();
        fs::write(base.join("x/y/z.txt"), "").unwrap();

        let pattern = format!("{}/**/z.txt", base.join("x").display());
        let result = run_glob(&pattern, base.to_str().unwrap()).await;
        assert_eq!(result.content, "x/y/z.txt");
    }
}
