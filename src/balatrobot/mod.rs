use balatro_rs::game::Game;
use serde::Serialize;
use serde_json::Value;

use crate::balatrobot::jsonrpc::RpcClient;

pub mod jsonrpc;
pub mod model;

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 12346;

/// Thin typed wrapper around the BalatroBot JSON-RPC API.
///
/// Every mutating endpoint returns the post-action gamestate, which we parse
/// into the simulator `Game` so the caller never has to ask for it separately.
pub struct BalatroBot {
    rpc: RpcClient,
}

type BotResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

impl BalatroBot {
    pub fn new(ip: &str, port: u16) -> Self {
        Self {
            rpc: RpcClient::new(ip, port),
        }
    }

    /// Raw JSON-RPC call, useful for endpoints without a typed wrapper yet.
    pub async fn call<P: Serialize>(&self, method: &str, params: P) -> BotResult<Value> {
        self.rpc.call(method, params).await
    }

    async fn game_call<P: Serialize>(&self, method: &str, params: P) -> BotResult<Game> {
        let raw = self.rpc.call(method, params).await?;
        model::parse_gamestate(raw)
    }

    pub async fn health(&self) -> BotResult<Value> {
        self.rpc.call("health", serde_json::json!({})).await
    }

    pub async fn get_raw_gamestate(&self) -> BotResult<Value> {
        self.rpc.call("gamestate", serde_json::json!({})).await
    }

    pub async fn get_gamestate(&self) -> BotResult<Game> {
        self.game_call("gamestate", serde_json::json!({})).await
    }

    pub async fn return_to_menu(&self) -> BotResult<Game> {
        self.game_call("menu", serde_json::json!({})).await
    }

    pub async fn start_run(&self, stake: &str, deck: &str) -> BotResult<Game> {
        self.start_run_seeded(stake, deck, None).await
    }

    /// Start a run with an explicit Balatro seed string, when provided.
    pub async fn start_run_seeded(
        &self,
        stake: &str,
        deck: &str,
        seed: Option<&str>,
    ) -> BotResult<Game> {
        self.return_to_menu().await?;
        let mut params = serde_json::json!({ "stake": stake, "deck": deck });
        if let Some(seed) = seed {
            params["seed"] = serde_json::json!(seed);
        }
        self.game_call("start", params).await
    }

    // --- blind selection -------------------------------------------------

    pub async fn select_blind(&self) -> BotResult<Game> {
        self.game_call("select", serde_json::json!({})).await
    }

    /// Force a specific blind from `BLIND_SELECT` (Boss takes an optional
    /// `bl_*` key).
    pub async fn force_blind(&self, blind: &str, boss: Option<&str>) -> BotResult<Game> {
        let mut params = serde_json::json!({ "blind": blind });
        if let Some(boss) = boss {
            params["boss"] = serde_json::json!(boss);
        }
        self.game_call("force_blind", params).await
    }

    // --- hand actions ----------------------------------------------------

    pub async fn play_hand(&self, indices: &[usize]) -> BotResult<Game> {
        self.game_call("play", serde_json::json!({ "cards": indices }))
            .await
    }

    pub async fn discard_hand(&self, indices: &[usize]) -> BotResult<Game> {
        self.game_call("discard", serde_json::json!({ "cards": indices }))
            .await
    }

    /// Reorder cards in hand. `order` must be a full permutation of the
    /// current 0-based hand indices.
    pub async fn rearrange_hand(&self, order: &[usize]) -> BotResult<Game> {
        self.game_call("rearrange", serde_json::json!({ "hand": order }))
            .await
    }

    /// Reorder jokers. `order` must be a full permutation of the current
    /// 0-based joker indices.
    pub async fn rearrange_jokers(&self, order: &[usize]) -> BotResult<Game> {
        self.game_call("rearrange", serde_json::json!({ "jokers": order }))
            .await
    }

    /// Sort the hand using the client's own comparator.
    pub async fn sort_hand(&self, sort: balatro_rs::action::SortBy) -> BotResult<Game> {
        let by = match sort {
            balatro_rs::action::SortBy::Rank => "rank",
            balatro_rs::action::SortBy::Suit => "suit",
        };
        self.game_call("sort", serde_json::json!({ "by": by }))
            .await
    }

    /// Sell the joker at a 0-based index in the live joker area.
    pub async fn sell_joker(&self, index: usize) -> BotResult<Game> {
        self.game_call("sell", serde_json::json!({ "joker": index }))
            .await
    }

    // --- round / shop transitions ---------------------------------------

    pub async fn cash_out(&self) -> BotResult<Game> {
        self.game_call("cash_out", serde_json::json!({})).await
    }

    pub async fn next_round(&self) -> BotResult<Game> {
        self.game_call("next_round", serde_json::json!({})).await
    }

    // --- test / fidelity helpers ----------------------------------------

    pub async fn add(&self, params: Value) -> BotResult<Game> {
        self.game_call("add", params).await
    }

    pub async fn set(&self, params: Value) -> BotResult<Game> {
        self.game_call("set", params).await
    }

    pub async fn save(&self, path: &str) -> BotResult<Value> {
        self.rpc
            .call("save", serde_json::json!({ "path": path }))
            .await
    }

    pub async fn load(&self, path: &str) -> BotResult<Value> {
        self.rpc
            .call("load", serde_json::json!({ "path": path }))
            .await
    }
}
