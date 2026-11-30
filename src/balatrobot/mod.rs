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

/// Result type for live client calls: the post-action state or a boxed error.
pub type BotResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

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

    // --- shop / pack actions ---------------------------------------------
    //
    // Live wrappers address offers by the client's own 0-based indices. The
    // model import stores those indices in `ShopOffer::client_index`; offers
    // produced by simulation carry `None`, so these wrappers require an offer
    // imported from a live gamestate. Every wrapper validates the index
    // against the client's raw gamestate before sending, then parses the
    // post-action gamestate.

    /// Buy the shop card (Joker, consumable, or playing card) at the client's
    /// mixed `shop.cards` index.
    pub async fn buy_shop_card(&self, index: usize) -> BotResult<Game> {
        let live = self.live_state().await?;
        live.require_card("shop", index)?;
        self.buy_at("card", index).await
    }

    /// Buy the Joker at the client's mixed `shop.cards` index.
    pub async fn buy_joker(&self, index: usize) -> BotResult<Game> {
        let live = self.live_state().await?;
        let offer = live.require_card("shop", index)?;
        Self::require_offer_kind(offer, index, "joker")?;
        self.buy_at("card", index).await
    }

    /// Buy the consumable (Tarot/Planet/Spectral) at the client's mixed
    /// `shop.cards` index.
    pub async fn buy_consumable(&self, index: usize) -> BotResult<Game> {
        let live = self.live_state().await?;
        let offer = live.require_card("shop", index)?;
        Self::require_offer_kind(offer, index, "consumable")?;
        self.buy_at("card", index).await
    }

    /// Buy the playing card at the client's mixed `shop.cards` index.
    pub async fn buy_playing_card(&self, index: usize) -> BotResult<Game> {
        let live = self.live_state().await?;
        let offer = live.require_card("shop", index)?;
        Self::require_offer_kind(offer, index, "playing card")?;
        self.buy_at("card", index).await
    }

    /// Buy the voucher at the client's `vouchers` index.
    pub async fn buy_voucher(&self, index: usize) -> BotResult<Game> {
        let live = self.live_state().await?;
        live.require_card("vouchers", index)?;
        self.buy_at("voucher", index).await
    }

    /// Buy the booster pack at the client's `packs` index.
    pub async fn buy_pack(&self, index: usize) -> BotResult<Game> {
        let live = self.live_state().await?;
        live.require_card("packs", index)?;
        self.buy_at("pack", index).await
    }

    /// Reroll the shop.
    pub async fn reroll(&self) -> BotResult<Game> {
        self.game_call("reroll", serde_json::json!({}))
            .await
            .map_err(|error| format!("reroll: {error}").into())
    }

    /// Use the consumable at a 0-based index in the live consumable area,
    /// optionally targeting 0-based hand indices. Target-bearing Tarots and
    /// Spectrals need the targets; the client rejects the call otherwise.
    pub async fn use_consumable(&self, index: usize, targets: &[usize]) -> BotResult<Game> {
        let live = self.live_state().await?;
        live.require_card("consumables", index)?;
        for target in targets {
            live.require_card("hand", *target)?;
        }
        let mut params = serde_json::json!({ "consumable": index });
        if !targets.is_empty() {
            params["cards"] = serde_json::json!(targets);
        }
        self.game_call("use", params)
            .await
            .map_err(|error| format!("use consumable {index}: {error}").into())
    }

    /// Sell the consumable at a 0-based index in the live consumable area.
    pub async fn sell_consumable(&self, index: usize) -> BotResult<Game> {
        let live = self.live_state().await?;
        live.require_card("consumables", index)?;
        self.game_call("sell", serde_json::json!({ "consumable": index }))
            .await
            .map_err(|error| format!("sell consumable {index}: {error}").into())
    }

    /// Pick the card at a 0-based index of the open booster, optionally
    /// targeting 0-based hand indices. Mega packs stay open after the first
    /// pick; call this again with the new contents (or `skip_pack`).
    pub async fn pick_pack(&self, card: usize, targets: &[usize]) -> BotResult<Game> {
        let live = self.live_state().await?;
        live.require_pack_open()?;
        live.require_card("pack", card)?;
        for target in targets {
            live.require_card("hand", *target)?;
        }
        let mut params = serde_json::json!({ "card": card });
        if !targets.is_empty() {
            params["targets"] = serde_json::json!(targets);
        }
        self.game_call("pack", params)
            .await
            .map_err(|error| format!("pick pack card {card}: {error}").into())
    }

    /// Skip the remaining picks of the open booster.
    pub async fn skip_pack(&self) -> BotResult<Game> {
        let live = self.live_state().await?;
        live.require_pack_open()?;
        self.game_call("pack", serde_json::json!({ "skip": true }))
            .await
            .map_err(|error| format!("skip pack: {error}").into())
    }

    /// Skip the current Small/Big blind from `BLIND_SELECT`. The client
    /// defines which blind is on deck; this wrapper takes no blind argument.
    pub async fn skip_blind(&self) -> BotResult<Game> {
        let live = self.live_state().await?;
        if live.state() != "BLIND_SELECT" {
            return Err(format!(
                "skip blind: client is in state {}; expected BLIND_SELECT",
                live.state()
            )
            .into());
        }
        self.game_call("skip", serde_json::json!({}))
            .await
            .map_err(|error| format!("skip blind: {error}").into())
    }

    async fn live_state(&self) -> BotResult<LiveState> {
        Ok(LiveState(self.get_raw_gamestate().await?))
    }

    async fn buy_at(&self, field: &str, index: usize) -> BotResult<Game> {
        self.game_call("buy", serde_json::json!({ field: index }))
            .await
            .map_err(|error| format!("buy {field} {index}: {error}").into())
    }

    fn require_offer_kind(offer: &Value, index: usize, expected: &str) -> BotResult<()> {
        let actual = shop_offer_kind(offer);
        if actual == expected {
            Ok(())
        } else {
            Err(format!("shop index {index} is a {actual} offer, not a {expected}").into())
        }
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

/// A snapshot of the client's raw gamestate, used to reject an out-of-range
/// action with a clear local error before sending it.
struct LiveState(Value);

impl LiveState {
    /// The `cards` array of one client area (`shop`, `vouchers`, `packs`,
    /// `consumables`, `pack`, `hand`, ...). Missing areas are empty.
    fn cards(&self, area: &str) -> &[Value] {
        self.0
            .get(area)
            .and_then(|value| value.get("cards"))
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn state(&self) -> &str {
        self.0
            .get("state")
            .and_then(Value::as_str)
            .unwrap_or_default()
    }

    fn require_card(&self, area: &str, index: usize) -> BotResult<&Value> {
        self.cards(area).get(index).ok_or_else(|| {
            format!(
                "{area} index {index} is out of range: the client has {} item(s)",
                self.cards(area).len()
            )
            .into()
        })
    }

    fn require_pack_open(&self) -> BotResult<()> {
        if self.state() == "SMODS_BOOSTER_OPENED" && !self.cards("pack").is_empty() {
            Ok(())
        } else {
            Err(format!(
                "no booster pack is open (client state {}); buy a pack first",
                self.state()
            )
            .into())
        }
    }
}

/// Classify a raw shop offer by the client's `set` field, falling back to the
/// key prefix for older payloads that omit it.
fn shop_offer_kind(offer: &Value) -> &'static str {
    match offer.get("set").and_then(Value::as_str).unwrap_or_default() {
        "JOKER" => "joker",
        "TAROT" | "PLANET" | "SPECTRAL" | "CONSUMABLE" => "consumable",
        "DEFAULT" | "ENHANCED" => "playing card",
        "" => match offer.get("key").and_then(Value::as_str).unwrap_or_default() {
            key if key.starts_with("j_") => "joker",
            key if key.starts_with('c') => "consumable",
            "" => "unknown",
            _ => "playing card",
        },
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn live_shop() -> LiveState {
        LiveState(json!({
            "state": "SHOP",
            "hand": { "cards": [{ "key": "S_A", "set": "DEFAULT" }] },
            "shop": { "cards": [
                { "key": "j_joker", "set": "JOKER" },
                { "key": "c_fool", "set": "TAROT" },
                { "key": "S_A", "set": "DEFAULT" },
                // Older payloads omit `set`; the key prefix classifies it.
                { "key": "j_blueprint" },
                { "key": "c_soul" },
            ] },
        }))
    }

    #[test]
    fn live_state_reports_out_of_range_indices() {
        let live = live_shop();
        assert!(live.require_card("shop", 4).is_ok());
        let error = live
            .require_card("shop", 5)
            .expect_err("index 5 is out of range");
        assert!(error.to_string().contains("shop index 5"));
        assert!(live.require_card("vouchers", 0).is_err());
    }

    #[test]
    fn shop_offer_kinds_come_from_set_or_key_prefix() {
        let live = live_shop();
        assert_eq!(
            shop_offer_kind(live.require_card("shop", 0).unwrap()),
            "joker"
        );
        assert_eq!(
            shop_offer_kind(live.require_card("shop", 1).unwrap()),
            "consumable"
        );
        assert_eq!(
            shop_offer_kind(live.require_card("shop", 2).unwrap()),
            "playing card"
        );
        assert_eq!(
            shop_offer_kind(live.require_card("shop", 3).unwrap()),
            "joker"
        );
        assert_eq!(
            shop_offer_kind(live.require_card("shop", 4).unwrap()),
            "consumable"
        );
        assert_eq!(shop_offer_kind(&json!({ "set": "VOUCHER" })), "unknown");
    }

    #[test]
    fn live_state_requires_an_open_pack() {
        let shop = live_shop();
        assert!(shop.require_pack_open().is_err());

        let open = LiveState(json!({
            "state": "SMODS_BOOSTER_OPENED",
            "pack": { "cards": [{ "key": "c_fool", "set": "TAROT" }] },
        }));
        assert!(open.require_pack_open().is_ok());
        assert!(open.require_card("pack", 0).is_ok());

        let empty = LiveState(json!({
            "state": "SMODS_BOOSTER_OPENED",
            "pack": { "cards": [] },
        }));
        assert!(empty.require_pack_open().is_err());
    }
}
