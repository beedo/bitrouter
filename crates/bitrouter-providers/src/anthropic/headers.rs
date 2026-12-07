//! Header constants for the Anthropic provider's request shaping.
//!
//! These mirror the values [`MessagesTransport::authorise`] would have set
//! by default — pulled out here so the OAuth-aware `AuthApplier` can apply
//! the same constants when no OAuth credential is in play.
//!
//! [`MessagesTransport::authorise`]: bitrouter_sdk::language_model::protocol::messages

/// The pinned `anthropic-version` value. Anthropic's API requires every
/// request to declare a version (`https://docs.anthropic.com/en/api/versioning`);
/// `2023-06-01` is the only released revision as of 2026-05 and what the
/// built-in catalog ships in `providers/anthropic.toml`.
pub const ANTHROPIC_VERSION: &str = "2023-06-01";

/// The `anthropic-beta` values the API requires for Claude Pro/Max OAuth
/// credentials. Without these, the upstream rejects requests bearing an
/// `sk-ant-oat…` token with a 401.
///
/// - `oauth-2025-04-20` — opt into the OAuth-credential code path.
/// - `claude-code-20250219` — opt into the Claude Code agent profile,
///   which is what the subscription endpoint admits agents under (see
///   the OpenClaw / OpenCode reference implementations, and the
///   `anthropic-transport-stream.ts` header builder in OpenClaw at
///   <https://github.com/openclaw/openclaw>).
pub const OAUTH_BETA_VALUES: &[&str] = &["claude-code-20250219", "oauth-2025-04-20"];

/// The current Claude Agent SDK identity block accepted by the Claude Code
/// subscription endpoint.
///
/// A standard Anthropic Messages client does not send this block. The
/// `claude-code` subscription applier prepends it while preserving the
/// client's own system instructions, making an explicit subscription route
/// wire-compatible with the first-party agent profile.
pub const CLAUDE_AGENT_SYSTEM_PROMPT: &str =
    "You are a Claude agent, built on Anthropic's Claude Agent SDK.";

/// The legacy Claude Code identity retained for idempotency with older clients.
pub const LEGACY_CLAUDE_CODE_SYSTEM_PROMPT: &str =
    "You are Claude Code, Anthropic's official CLI for Claude.";

/// The `user-agent` Claude Code sends. The OAuth path mirrors it so the
/// subscription endpoint sees a first-party-CLI-shaped request.
pub const CLAUDE_CODE_USER_AGENT: &str = "claude-cli/2.1.337";

/// Environment override for the Claude Code user-agent (full header value).
pub const CLAUDE_CODE_USER_AGENT_ENV: &str = "BITROUTER_CLAUDE_CODE_USER_AGENT";

/// How long a detected Claude Code version is trusted before re-checking.
const CLAUDE_VERSION_TTL: std::time::Duration = std::time::Duration::from_secs(3600);

/// The user-agent to send as Claude Code. The subscription endpoint rejects
/// CLI versions it considers too old, and Claude Code auto-updates, so a
/// pinned value breaks on its own over time. Resolution order:
/// 1. `BITROUTER_CLAUDE_CODE_USER_AGENT`, when set and non-empty;
/// 2. `claude-cli/<version>` from the installed `claude --version`
///    (re-checked hourly, so a Claude Code update is picked up without a
///    restart);
/// 3. [`CLAUDE_CODE_USER_AGENT`].
pub fn claude_code_user_agent() -> String {
    if let Ok(value) = std::env::var(CLAUDE_CODE_USER_AGENT_ENV) {
        let value = value.trim();
        if !value.is_empty() && reqwest::header::HeaderValue::from_str(value).is_ok() {
            return value.to_string();
        }
    }
    static CACHE: std::sync::Mutex<Option<(std::time::Instant, String)>> =
        std::sync::Mutex::new(None);
    let mut cache = CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((at, value)) = cache.as_ref()
        && at.elapsed() < CLAUDE_VERSION_TTL
    {
        return value.clone();
    }
    let value = detect_claude_cli_version()
        .map(|version| format!("claude-cli/{version}"))
        .unwrap_or_else(|| CLAUDE_CODE_USER_AGENT.to_string());
    *cache = Some((std::time::Instant::now(), value.clone()));
    value
}

/// The installed Claude Code version (`2.1.337` from `2.1.337 (Claude Code)`),
/// or `None` when `claude` is missing, slow (>5 s) or prints something else.
fn detect_claude_cli_version() -> Option<String> {
    let mut child = std::process::Command::new("claude")
        .arg("--version")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(Some(_)) | Err(_) => return None,
            Ok(None) if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
        }
    }
    let mut out = String::new();
    std::io::Read::read_to_string(&mut child.stdout.take()?, &mut out).ok()?;
    parse_claude_version(&out)
}

/// `"2.1.337 (Claude Code)\n"` → `Some("2.1.337")`; anything not starting
/// with a dotted numeric version → `None`.
fn parse_claude_version(output: &str) -> Option<String> {
    let token = output.split_whitespace().next()?;
    let parts: Vec<&str> = token.split('.').collect();
    (parts.len() >= 2
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())))
    .then(|| token.to_string())
}

#[cfg(test)]
mod user_agent_tests {
    use super::*;

    #[test]
    fn parses_claude_version_output() {
        assert_eq!(
            parse_claude_version("2.1.337 (Claude Code)\n").as_deref(),
            Some("2.1.337")
        );
        assert_eq!(parse_claude_version("3.0.1").as_deref(), Some("3.0.1"));
        assert_eq!(parse_claude_version(""), None);
        assert_eq!(parse_claude_version("command not found"), None);
        assert_eq!(parse_claude_version("2..1"), None);
        assert_eq!(parse_claude_version("v2.1.0"), None);
    }

    #[test]
    fn resolved_user_agent_is_a_valid_header() {
        let ua = claude_code_user_agent();
        assert!(
            ua.starts_with("claude-cli/") || std::env::var(CLAUDE_CODE_USER_AGENT_ENV).is_ok()
        );
        assert!(reqwest::header::HeaderValue::from_str(&ua).is_ok());
    }
}

/// The `x-app` value Claude Code sends on OAuth requests.
pub const CLAUDE_CODE_X_APP: &str = "cli";
