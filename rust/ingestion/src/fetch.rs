//! Polite HTTP: one request at a time, a minimum gap between requests, retries only for
//! network errors and HTTP 5xx, and never for 4xx (a 404 usually means "not published").

use crate::config::Settings;
use anyhow::Result;
use std::time::{Duration, Instant};

pub enum Outcome {
    Ok { status: u16, content_type: Option<String>, body: Vec<u8> },
    Http { status: u16 },   // non-success HTTP status (no retry for 4xx)
    Network(String),        // connection/timeout error after all attempts
}

pub struct PoliteClient {
    client: reqwest::blocking::Client,
    gap: Duration,
    retry_wait: Duration,
    max_attempts: u32,
    last: Option<Instant>,
}

impl PoliteClient {
    pub fn new(s: &Settings) -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .user_agent(s.http.user_agent.clone())
            .timeout(Duration::from_secs(s.http.timeout_seconds))
            .build()?;
        Ok(Self {
            client,
            gap: Duration::from_secs_f64(s.http.min_seconds_between_requests),
            retry_wait: Duration::from_secs(s.http.retry_wait_seconds),
            max_attempts: s.http.max_attempts,
            last: None,
        })
    }

    fn wait_turn(&mut self) {
        if let Some(t) = self.last {
            let since = t.elapsed();
            if since < self.gap {
                std::thread::sleep(self.gap - since);
            }
        }
        self.last = Some(Instant::now());
    }

    pub fn get(&mut self, url: &str) -> Outcome {
        let mut last_err = String::new();
        for attempt in 1..=self.max_attempts {
            if attempt > 1 {
                std::thread::sleep(self.retry_wait);
            }
            self.wait_turn();
            tracing::info!(url, attempt, "GET");
            match self.client.get(url).send() {
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    if resp.status().is_success() {
                        let content_type = resp.headers().get(reqwest::header::CONTENT_TYPE)
                            .and_then(|v| v.to_str().ok()).map(str::to_owned);
                        match resp.bytes() {
                            Ok(b) => return Outcome::Ok { status, content_type, body: b.to_vec() },
                            Err(e) => last_err = format!("reading body: {e}"),
                        }
                    } else if resp.status().is_server_error() {
                        last_err = format!("HTTP {status}");
                    } else {
                        return Outcome::Http { status };
                    }
                }
                Err(e) => last_err = e.to_string(),
            }
            tracing::warn!(url, attempt, error = %last_err, "attempt failed");
        }
        Outcome::Network(last_err)
    }
}
