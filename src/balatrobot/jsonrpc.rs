use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Serialize)]
struct RpcRequest<'a, T> {
    jsonrpc: &'a str,
    method: &'a str,
    params: T,
    id: u64,
}

#[derive(Deserialize, Serialize)]
struct RpcResponse {
    result: Option<Value>,
    error: Option<Value>,
}

pub struct RpcClient {
    client: Client,
    url: Url,
    request_id: AtomicU64,
}

impl RpcClient {
    pub fn new(ip: &str, port: u16) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .expect("build reqwest client");
        Self {
            client,
            url: Url::parse(&format!("http://{}:{}", ip, port)).unwrap(),
            request_id: AtomicU64::new(1),
        }
    }

    pub async fn call<P: Serialize>(
        &self,
        method: &str,
        params: P,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        let id = self.request_id.fetch_add(1, Ordering::SeqCst);
        let rpc_req = RpcRequest {
            jsonrpc: "2.0",
            method,
            params,
            id,
        };

        let res: RpcResponse = self
            .client
            .post(self.url.clone())
            .json(&rpc_req)
            .send()
            .await?
            .json()
            .await?;

        if let Some(err) = res.error {
            // The client sends `{ "name": "...", "message": "..." }`; surface
            // those fields instead of an opaque JSON blob so callers can log
            // or match on the client's own reason.
            let name = err
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("RPC_ERROR");
            let message = err
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| err.to_string());
            return Err(format!("{method}: {name}: {message}").into());
        }

        Ok(res.result.unwrap_or(Value::Null))
    }
}
