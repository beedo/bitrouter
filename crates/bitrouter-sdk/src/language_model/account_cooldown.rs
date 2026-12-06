//! Per-account cooldown for multi-account providers.
//!
//! A multi-account provider expands into one routing target per account, and
//! the fallback chain walks them in order. Without memory, an account whose
//! subscription quota is exhausted (429 / 402) or whose credential is broken
//! (401) or whose host is unreachable is retried first on *every* request, paying a failed upstream
//! round trip each time. [`AccountCooldowns`] remembers such accounts until
//! their `Retry-After` (or a default) elapses and moves them to the end of the
//! chain. Nothing is ever dropped: when every account is cooling the full chain
//! is still tried, soonest-expiring first.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::error::BitrouterError;
use crate::language_model::types::RoutingTarget;

/// Cooldown for an account whose host refused the connection: short, because
/// the host may come back quickly, but long enough to stop paying a failed
/// connect on every request while it is down.
pub const UNREACHABLE_COOLDOWN_SECS: u64 = 60;

/// Process-wide cooldown table keyed by `(provider, account_label)`.
#[derive(Debug)]
pub struct AccountCooldowns {
    until: Mutex<HashMap<(String, String), Instant>>,
    default: Duration,
    max: Duration,
}

impl AccountCooldowns {
    /// `default` applies when the upstream gave no `Retry-After`; every
    /// cooldown is clamped to `max`.
    pub fn new(default: Duration, max: Duration) -> Self {
        Self {
            until: Mutex::new(HashMap::new()),
            default,
            max,
        }
    }

    /// Put `(provider, label)` on cooldown starting at `now`.
    pub fn mark(&self, provider: &str, label: &str, retry_after_secs: Option<u64>, now: Instant) {
        let wait = retry_after_secs
            .map(Duration::from_secs)
            .unwrap_or(self.default)
            .min(self.max);
        let mut until = self.until.lock().unwrap_or_else(|e| e.into_inner());
        until.insert((provider.to_string(), label.to_string()), now + wait);
    }

    /// Whether `(provider, label)` is still cooling at `now`. Expired entries
    /// are dropped as they are read.
    pub fn is_cooling(&self, provider: &str, label: &str, now: Instant) -> bool {
        self.expiry(provider, label, now).is_some()
    }

    fn expiry(&self, provider: &str, label: &str, now: Instant) -> Option<Instant> {
        let mut until = self.until.lock().unwrap_or_else(|e| e.into_inner());
        let key = (provider.to_string(), label.to_string());
        match until.get(&key) {
            Some(t) if *t > now => Some(*t),
            Some(_) => {
                until.remove(&key);
                None
            }
            None => None,
        }
    }

    /// Stable partition of `chain`: targets that are not cooling keep their
    /// order and come first; cooling accounts follow, soonest expiry first.
    pub fn order(&self, chain: &[RoutingTarget], now: Instant) -> Vec<RoutingTarget> {
        let mut ready = Vec::with_capacity(chain.len());
        let mut cooling = Vec::new();
        for target in chain {
            match target
                .account_label
                .as_deref()
                .and_then(|label| self.expiry(&target.provider_name, label, now))
            {
                Some(expiry) => cooling.push((expiry, target.clone())),
                None => ready.push(target.clone()),
            }
        }
        cooling.sort_by_key(|(expiry, _)| *expiry);
        ready.extend(cooling.into_iter().map(|(_, t)| t));
        ready
    }
}

/// `Some(retry_after)` when `err` means this *account* should cool down:
/// quota / rate limit (429), credit exhaustion (402), or a rejected
/// credential (401). `None` for transient or request-shaped errors.
pub fn cooldown_worthy(err: &BitrouterError) -> Option<Option<u64>> {
    match err {
        BitrouterError::UpstreamRateLimited { retry_after, .. } => Some(*retry_after),
        BitrouterError::UpstreamPaymentRequired { .. } => Some(None),
        BitrouterError::Upstream { status: 429, .. } => Some(None),
        // 401 only: it arrives after the executor's refresh-on-401 retry, so the
        // credential is genuinely dead. 403 is often request-shaped (model
        // access, region, challenge page) and must not demote the account.
        BitrouterError::Upstream { status: 401, .. } => Some(None),
        BitrouterError::UpstreamUnavailable => Some(Some(UNREACHABLE_COOLDOWN_SECS)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::BitrouterError;
    use crate::language_model::types::{ApiProtocol, RoutingTarget};
    use std::time::{Duration, Instant};

    fn hop(provider: &str, label: Option<&str>) -> RoutingTarget {
        RoutingTarget {
            provider_name: provider.to_string(),
            service_id: "m".to_string(),
            api_base: "https://example.invalid".to_string(),
            api_key: String::new(),
            api_protocol: ApiProtocol::ChatCompletions,
            chat_token_limit_field: None,
            chat_supports_store: None,
            chat_supports_stream_options: None,
            reasoning_effort: None,
            account_label: label.map(str::to_string),
            api_key_override: None,
            api_base_override: None,
            auth_scheme: Default::default(),
            headers: Vec::new(),
        }
    }

    fn chain() -> Vec<RoutingTarget> {
        vec![
            hop("openai-codex", Some("personal")),
            hop("openai-codex", Some("work")),
            hop("claude-code", None),
        ]
    }

    fn labels(chain: &[RoutingTarget]) -> Vec<Option<String>> {
        chain.iter().map(|t| t.account_label.clone()).collect()
    }

    fn cd() -> AccountCooldowns {
        AccountCooldowns::new(Duration::from_secs(300), Duration::from_secs(21_600))
    }

    #[test]
    fn order_moves_cooling_account_last() {
        let c = cd();
        let t0 = Instant::now();
        c.mark("openai-codex", "personal", Some(60), t0);
        assert_eq!(
            labels(&c.order(&chain(), t0)),
            vec![Some("work".into()), None, Some("personal".into())]
        );
    }

    #[test]
    fn order_keeps_all_targets_when_all_cooling() {
        let c = cd();
        let t0 = Instant::now();
        c.mark("openai-codex", "work", Some(120), t0);
        c.mark("openai-codex", "personal", Some(30), t0);
        let ordered = c.order(&chain(), t0);
        assert_eq!(ordered.len(), 3);
        assert_eq!(
            labels(&ordered),
            vec![None, Some("personal".into()), Some("work".into())]
        );
    }

    #[test]
    fn mark_clamps_to_max_and_defaults() {
        let c = cd();
        let t0 = Instant::now();
        c.mark("openai-codex", "personal", Some(999_999), t0);
        assert!(c.is_cooling("openai-codex", "personal", t0 + Duration::from_secs(21_599)));
        assert!(!c.is_cooling("openai-codex", "personal", t0 + Duration::from_secs(21_601)));

        c.mark("openai-codex", "work", None, t0);
        assert!(c.is_cooling("openai-codex", "work", t0 + Duration::from_secs(299)));
        assert!(!c.is_cooling("openai-codex", "work", t0 + Duration::from_secs(301)));
    }

    #[test]
    fn cooldown_expires_and_restores_order() {
        let c = cd();
        let t0 = Instant::now();
        c.mark("openai-codex", "personal", Some(10), t0);
        assert_eq!(
            labels(&c.order(&chain(), t0 + Duration::from_secs(11))),
            labels(&chain())
        );
    }

    #[test]
    fn cooldown_worthy_classifies() {
        assert_eq!(
            cooldown_worthy(&BitrouterError::UpstreamRateLimited {
                retry_after: Some(17),
                detail: None
            }),
            Some(Some(17))
        );
        assert_eq!(
            cooldown_worthy(&BitrouterError::Upstream {
                status: 401,
                message: "x".into()
            }),
            Some(None)
        );
        assert_eq!(
            cooldown_worthy(&BitrouterError::Upstream {
                status: 403,
                message: "x".into()
            }),
            None,
            "403 is often request-shaped (model access, region); never cool an account on it"
        );
        assert_eq!(
            cooldown_worthy(&BitrouterError::Upstream {
                status: 400,
                message: "x".into()
            }),
            None
        );
        assert_eq!(cooldown_worthy(&BitrouterError::UpstreamTimeout), None);
        assert_eq!(
            cooldown_worthy(&BitrouterError::UpstreamUnavailable),
            Some(Some(UNREACHABLE_COOLDOWN_SECS)),
            "an unreachable host (connection refused) cools briefly"
        );
    }
}
